//! Shared GPU-swap lock wait used by passthrough and native `[models]` mode.
//!
//! Chat and other inference requests wait while `bloomery-swap` holds the
//! lock. Read-only status, models, and health routes skip this gate.

use serde::Deserialize;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Operator settings for the GPU-swap wait gate.
#[derive(Debug, Clone)]
pub struct SwapGateConfig {
    pub lock_path: PathBuf,
    pub hold_secs: u64,
    /// When set, native inference also waits until this Basalt origin is healthy.
    pub health_origin: Option<String>,
}

/// Optional `[gpu_swap]` table. Omitted fields inherit `[passthrough]`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct GpuSwapConfig {
    #[serde(default)]
    pub lock_path: Option<PathBuf>,
    #[serde(default)]
    pub hold_secs: Option<u64>,
}

pub fn default_lock_path() -> PathBuf {
    PathBuf::from("/tmp/bloomery-swap.lock")
}

pub fn default_hold_secs() -> u64 {
    900
}

impl SwapGateConfig {
    pub fn resolve(
        gpu_swap: &GpuSwapConfig,
        passthrough_lock: &Path,
        passthrough_hold_secs: u64,
        health_origin: Option<String>,
    ) -> Self {
        Self {
            lock_path: gpu_swap
                .lock_path
                .clone()
                .unwrap_or_else(|| passthrough_lock.to_path_buf()),
            hold_secs: gpu_swap.hold_secs.unwrap_or(passthrough_hold_secs),
            health_origin,
        }
    }

    /// Wait until the swap lock is free and Basalt is reachable again.
    pub fn wait_until_ready(&self) -> Result<(), String> {
        let start = Instant::now();
        let hold = Duration::from_secs(self.hold_secs);
        loop {
            let swapping = swap_lock_held(&self.lock_path);
            let restoring = bloomery_swap::restore_pending(&self.lock_path);
            if !swapping && self.engine_ready() {
                return Ok(());
            }
            if !swapping && !restoring && start.elapsed() > Duration::from_secs(2) {
                if let Some(origin) = &self.health_origin {
                    if !engine_reachable(origin) {
                        return Err(format!("Basalt at {origin} is not reachable"));
                    }
                } else {
                    return Ok(());
                }
            }
            if start.elapsed() > hold {
                return Err(format!(
                    "timed out holding request until the GPU swap lock at {} released",
                    self.lock_path.display()
                ));
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    /// The error code of a request this gate gave up on. Without a Basalt
    /// origin only the swap itself can hold a request that long.
    pub fn unavailable_code(&self) -> &'static str {
        match self.health_origin {
            Some(_) => "basalt_unavailable",
            None => "gpu_swap_timeout",
        }
    }

    fn engine_ready(&self) -> bool {
        match &self.health_origin {
            Some(origin) => basalt_healthy(origin),
            None => true,
        }
    }
}

/// True when another process currently holds the swap lock.
pub fn swap_lock_held(path: &Path) -> bool {
    bloomery_swap::lock::swap_in_progress(path)
}

/// True for native inference routes that must wait out a GPU swap.
pub fn native_inference_request(method: &str, segments: &[String]) -> bool {
    let parts: Vec<&str> = segments.iter().map(String::as_str).collect();
    matches!(
        (method, parts.as_slice()),
        ("POST", ["v1", "chat", "completions"])
            | ("POST", ["agents"])
            | ("POST", ["agents", _, "infer"])
            | ("POST", ["agents", _, "resume"])
            | ("POST", ["agents", _, "suspend"])
            | ("POST", ["agents", _, "task"])
            | ("DELETE", ["agents", _])
            | ("POST", ["models", _, "unload"])
    )
}

/// Quick Basalt `/health` probe used by native `GET /health`.
pub fn probe_health(origin: &str) -> bool {
    basalt_healthy(origin)
}

fn engine_reachable(origin: &str) -> bool {
    parse_origin(origin)
        .ok()
        .and_then(|(host, port)| TcpStream::connect((host.as_str(), port)).ok())
        .is_some()
}

fn basalt_healthy(origin: &str) -> bool {
    let Ok((host, port)) = parse_origin(origin) else {
        return false;
    };
    let Ok(mut stream) = TcpStream::connect((host.as_str(), port)) else {
        return false;
    };
    stream
        .set_read_timeout(Some(Duration::from_millis(400)))
        .ok();
    stream
        .set_write_timeout(Some(Duration::from_millis(400)))
        .ok();
    let req = format!("GET /health HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n");
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut raw = Vec::new();
    if stream.read_to_end(&mut raw).is_err() {
        return false;
    }
    let text = String::from_utf8_lossy(&raw);
    let Some((_, body)) = text.split_once("\r\n\r\n") else {
        return false;
    };
    health_loaded(body)
}

fn health_loaded(body: &str) -> bool {
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(body) {
        if v.get("loaded").and_then(|x| x.as_bool()) == Some(true) {
            return true;
        }
        if v.get("status").and_then(|x| x.as_str()) == Some("ok") {
            return v.get("loaded").and_then(|x| x.as_bool()).unwrap_or(true);
        }
    }
    false
}

fn parse_origin(origin: &str) -> Result<(String, u16), String> {
    let rest = origin
        .strip_prefix("http://")
        .ok_or_else(|| format!("Basalt URL must be http://host:port, got {origin}"))?;
    let hostport = rest.split('/').next().unwrap_or(rest);
    let (host, port) = hostport
        .rsplit_once(':')
        .ok_or_else(|| format!("Basalt URL needs a port: {origin}"))?;
    let port: u16 = port
        .parse()
        .map_err(|_| format!("Basalt port is not a number: {port}"))?;
    Ok((host.to_string(), port))
}
