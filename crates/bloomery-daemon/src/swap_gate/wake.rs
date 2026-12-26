//! Bringing Basalt back for a request that needs it.
//!
//! Basalt's server outlives its engine. After a crash or an unload it still
//! answers, and it loads its model for the next chat of its own, but a
//! native session request only gets an error. So the gate asks for the load.
//!
//! Whoever brings Basalt back holds the swap lock while it loads. That makes
//! the other waiters wait instead of asking too, in this daemon and any
//! other, and keeps a swap from starting on a card that is filling up.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::time::Duration;

use bloomery_swap::lock::SwapLock;
use bloomery_swap::{SwapConfig, SwapError};

use super::parse_origin;

/// What `GET /health` says about the engine behind the server.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Engine {
    Ready,
    /// The server is up with no engine, and none is on its way.
    Unloaded,
    /// Loading, not answering, or not saying.
    NotReady,
}

pub(super) fn engine(origin: &str) -> Engine {
    let probe = Duration::from_millis(400);
    match request(origin, "GET /health", "", probe) {
        Ok((_, body)) => read_health(&body),
        Err(_) => Engine::NotReady,
    }
}

fn read_health(body: &str) -> Engine {
    let Ok(health) = serde_json::from_str::<serde_json::Value>(body) else {
        return Engine::NotReady;
    };
    let says = |key: &str| health.get(key).and_then(serde_json::Value::as_bool);
    match (says("loaded"), says("loading")) {
        (Some(true), _) => Engine::Ready,
        (Some(false), Some(false)) => Engine::Unloaded,
        (Some(false), _) => Engine::NotReady,
        (None, _) if health["status"] == "ok" => Engine::Ready,
        (None, _) => Engine::NotReady,
    }
}

/// Has the Basalt at `origin` load its model, unless somebody else is
/// already bringing it back or swapping. `Ok` only means that it is worth
/// looking again.
pub(super) fn load_model(origin: &str, lock_path: &Path, wait: Duration) -> Result<(), String> {
    let Some(_lock) = take_lock(lock_path)? else {
        return Ok(());
    };
    // The one before may have finished between the look and the lock.
    if engine(origin) != Engine::Unloaded {
        return Ok(());
    }
    eprintln!("bloomery-daemon: Basalt at {origin} has no engine; having it load its model");
    match request(origin, "POST /v1/load", "{}", wait) {
        // 409: a request of Basalt's own got there first and is loading it.
        Ok((200 | 409, _)) => Ok(()),
        Ok((status, body)) => Err(format!(
            "Basalt at {origin} could not load its model: HTTP {status}: {body}"
        )),
        Err(e) => Err(format!(
            "Basalt at {origin} did not finish loading its model: {e}"
        )),
    }
}

/// Starts Basalt the way a swap brings it back, and waits until it serves.
pub(super) fn start_basalt(lock_path: &Path) -> Result<(), String> {
    let Some(_lock) = take_lock(lock_path)? else {
        return Ok(());
    };
    eprintln!("bloomery-daemon: Basalt is not running; starting it");
    SwapConfig::load(None)
        .and_then(|cfg| bloomery_swap::start_stopped_engine(&cfg))
        .map_err(|e| format!("Basalt is not running and could not be started: {e}"))
}

/// The swap lock, or `None` while somebody else has it.
fn take_lock(lock_path: &Path) -> Result<Option<SwapLock>, String> {
    match SwapLock::acquire(lock_path) {
        Ok(lock) => Ok(Some(lock)),
        Err(SwapError::Busy) => Ok(None),
        Err(e) => Err(e.to_string()),
    }
}

/// One request, answered whole within `wait` of the last byte that came.
fn request(origin: &str, line: &str, body: &str, wait: Duration) -> Result<(u16, String), String> {
    let (host, port) = parse_origin(origin)?;
    let mut stream =
        TcpStream::connect((host.as_str(), port)).map_err(|e| format!("connect: {e}"))?;
    // A zero timeout is refused, and would mean no limit.
    let wait = wait.max(Duration::from_millis(1));
    stream.set_read_timeout(Some(wait)).ok();
    stream.set_write_timeout(Some(wait)).ok();
    let head = format!(
        "{line} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(head.as_bytes())
        .map_err(|e| format!("ask: {e}"))?;
    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| format!("answer: {e}"))?;
    let text = String::from_utf8_lossy(&raw);
    let (head, body) = text.split_once("\r\n\r\n").ok_or("half an answer")?;
    let status = head
        .split_whitespace()
        .nth(1)
        .and_then(|status| status.parse().ok())
        .ok_or("no status")?;
    Ok((status, body.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn health_tells_a_dead_engine_from_a_loading_one() {
        for (body, engine) in [
            (
                r#"{"status":"ok","loaded":true,"loading":false}"#,
                Engine::Ready,
            ),
            (
                r#"{"status":"ok","loaded":false,"loading":false}"#,
                Engine::Unloaded,
            ),
            (
                r#"{"status":"ok","loaded":false,"loading":true}"#,
                Engine::NotReady,
            ),
            (r#"{"status":"ok","loaded":false}"#, Engine::NotReady),
            (r#"{"status":"ok"}"#, Engine::Ready),
            (r#"{"status":"starting"}"#, Engine::NotReady),
            ("<html>", Engine::NotReady),
        ] {
            assert_eq!(read_health(body), engine, "{body}");
        }
    }
}
