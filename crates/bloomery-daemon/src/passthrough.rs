//! Transparent OpenAI passthrough to an external Basalt server.
//!
//! Requests for the configured Basalt model are forwarded without rewriting
//! the body. Streaming SSE is copied incrementally. While a GPU swap holds
//! the swap lock, chat requests wait until Basalt is reachable again.

use serde::Deserialize;
use std::fs::OpenOptions;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::os::unix::io::AsRawFd;
use std::path::PathBuf;
use std::time::{Duration, Instant};
use tiny_http::Request;

/// Operator config for the Basalt passthrough. Dark by default.
#[derive(Debug, Clone, Deserialize)]
pub struct PassthroughConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_base_url")]
    pub base_url: String,
    #[serde(default = "default_model")]
    pub model: String,
    #[serde(default = "default_lock_path")]
    pub lock_path: PathBuf,
    #[serde(default = "default_hold_secs")]
    pub hold_secs: u64,
}

impl Default for PassthroughConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            base_url: default_base_url(),
            model: default_model(),
            lock_path: default_lock_path(),
            hold_secs: default_hold_secs(),
        }
    }
}

fn default_base_url() -> String {
    "http://127.0.0.1:8081/v1".into()
}
fn default_model() -> String {
    "Qwen4-35B-A3B".into()
}
fn default_lock_path() -> PathBuf {
    PathBuf::from("/tmp/bloomery-swap.lock")
}
fn default_hold_secs() -> u64 {
    900
}

impl PassthroughConfig {
    pub fn should_forward(&self, method: &str, segments: &[String], body: &str) -> bool {
        if !self.enabled {
            return false;
        }
        let parts: Vec<&str> = segments.iter().map(String::as_str).collect();
        match (method, parts.as_slice()) {
            ("GET", ["v1", "models"]) => true,
            ("POST", ["v1", "chat", "completions"]) => request_model(body)
                .map(|model| model == self.model)
                .unwrap_or(false),
            _ => false,
        }
    }

    pub fn forward(&self, request: Request, method: &str, path: &str, body: &str) {
        if let Err(err) = self.wait_for_upstream() {
            eprintln!("bloomery-daemon: passthrough failed: {err}");
            write_error(request, 502, &err);
            return;
        }
        if let Err(err) = self.forward_inner(request, method, path, body) {
            eprintln!("bloomery-daemon: passthrough failed: {err}");
        }
    }

    fn forward_inner(
        &self,
        request: Request,
        method: &str,
        path: &str,
        body: &str,
    ) -> Result<(), String> {
        let (host, port, prefix) = parse_base_url(&self.base_url)?;
        let upstream_path = join_path(&prefix, path);
        let mut upstream = TcpStream::connect((host.as_str(), port))
            .map_err(|e| format!("connect {host}:{port}: {e}"))?;
        upstream
            .set_read_timeout(Some(Duration::from_secs(self.hold_secs.max(30))))
            .ok();
        let req = format!(
            "{method} {upstream_path} HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        upstream
            .write_all(req.as_bytes())
            .map_err(|e| format!("write upstream: {e}"))?;

        let mut writer = request.into_writer();
        copy_stream(&mut upstream, &mut writer)?;
        writer.flush().ok();
        Ok(())
    }

    fn wait_for_upstream(&self) -> Result<(), String> {
        let (host, port, _) = parse_base_url(&self.base_url)?;
        let start = Instant::now();
        let hold = Duration::from_secs(self.hold_secs);
        loop {
            if TcpStream::connect((host.as_str(), port)).is_ok() {
                return Ok(());
            }
            let swapping = swap_lock_held(&self.lock_path);
            if !swapping && start.elapsed() > Duration::from_secs(2) {
                return Err(format!("Basalt at {host}:{port} is not reachable"));
            }
            if start.elapsed() > hold {
                return Err(format!(
                    "timed out holding request until Basalt at {host}:{port} returned"
                ));
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

fn request_model(body: &str) -> Option<String> {
    let value: serde_json::Value = serde_json::from_str(body).ok()?;
    value.get("model")?.as_str().map(str::to_string)
}

fn parse_base_url(url: &str) -> Result<(String, u16, String), String> {
    let rest = url
        .strip_prefix("http://")
        .ok_or_else(|| format!("passthrough base_url must be http://..., got {url}"))?;
    let (hostport, path) = rest.split_once('/').unwrap_or((rest, ""));
    let (host, port) = if let Some((h, p)) = hostport.rsplit_once(':') {
        (
            h.to_string(),
            p.parse::<u16>()
                .map_err(|_| format!("bad passthrough port in {url}"))?,
        )
    } else {
        (hostport.to_string(), 80)
    };
    let prefix = if path.is_empty() {
        String::new()
    } else {
        format!("/{path}")
    };
    Ok((host, port, prefix.trim_end_matches('/').to_string()))
}

fn join_path(prefix: &str, path: &str) -> String {
    if prefix.is_empty() || (path.starts_with("/v1") && prefix == "/v1") {
        path.to_string()
    } else {
        format!("{prefix}{path}")
    }
}

fn swap_lock_held(path: &PathBuf) -> bool {
    let Ok(file) = OpenOptions::new().read(true).write(true).open(path) else {
        return false;
    };
    let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if rc == 0 {
        unsafe {
            libc::flock(file.as_raw_fd(), libc::LOCK_UN);
        }
        false
    } else {
        true
    }
}

fn write_error(request: Request, status: u16, detail: &str) {
    let body = serde_json::json!({
        "error": {
            "message": detail,
            "type": "server_error",
            "code": "basalt_unavailable"
        }
    })
    .to_string();
    let mut writer = request.into_writer();
    let response = format!(
        "HTTP/1.1 {status} Bad Gateway\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = writer.write_all(response.as_bytes());
    let _ = writer.flush();
}

fn copy_stream(upstream: &mut TcpStream, writer: &mut dyn Write) -> Result<(), String> {
    let mut buf = [0u8; 8192];
    loop {
        let n = upstream
            .read(&mut buf)
            .map_err(|e| format!("read upstream: {e}"))?;
        if n == 0 {
            break;
        }
        writer
            .write_all(&buf[..n])
            .map_err(|e| format!("write client: {e}"))?;
        writer.flush().map_err(|e| format!("flush client: {e}"))?;
    }
    Ok(())
}
