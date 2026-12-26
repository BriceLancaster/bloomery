//! Asking bloomery-daemon to save its agents before their engine is stopped.
//!
//! A live agent's memory sits in the engine process, so stopping Basalt
//! loses it. With `[daemon] address` set, the swap calls the daemon's
//! `POST /gpu/release` once it holds the swap lock: the daemon writes every
//! live agent to disk, and unloads models it holds itself. Agents load back
//! on their next request after the swap.
//!
//! Off without an address, which is also how to undo it.

use crate::error::SwapError;
use crate::http;
use serde::Deserialize;
use std::time::Duration;

/// How long one call lets the daemon wait for a running reply. Short, so
/// that a cancelled swap does not hang on a long one: `run_swap` asks again.
const WAIT_MS: u64 = 2_000;

/// How long saving may take: several agents, each up to a full window.
const SAVE_TIMEOUT: Duration = Duration::from_secs(180);

/// What came of asking the daemon to let go of the GPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DaemonRelease {
    /// No daemon is configured.
    Off,
    /// A reply is still running, so nothing was saved yet. Holds what the
    /// daemon said it is busy with, if it did.
    Busy(Option<String>),
    /// `saved` agents are on disk. `note` names what could not be let go.
    Done { saved: usize, note: Option<String> },
}

/// Where the daemon listens, from `[daemon]` in `swap.toml`.
#[derive(Clone, PartialEq, Eq)]
pub struct DaemonAddress {
    pub host: String,
    pub port: u16,
    /// The daemon's own `[http] token`, if it has one.
    pub token: Option<String>,
}

/// Written out so that printing a `SwapConfig` cannot print the token.
impl std::fmt::Debug for DaemonAddress {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}:{}", self.host, self.port)
    }
}

impl DaemonAddress {
    /// `127.0.0.1:8181`, or the same with `http://` in front.
    pub fn parse(address: &str, token: Option<String>) -> Result<Self, SwapError> {
        let bare = address.trim().trim_end_matches('/');
        let bare = bare.strip_prefix("http://").unwrap_or(bare);
        bare.rsplit_once(':')
            .filter(|(host, _)| !host.is_empty() && !host.contains('/'))
            .and_then(|(host, port)| {
                Some(Self {
                    host: host.to_string(),
                    port: port.parse().ok()?,
                    token,
                })
            })
            .ok_or_else(|| {
                SwapError::Config(format!(
                    "[daemon] address {address:?} is not host:port, such as \"127.0.0.1:8181\""
                ))
            })
    }
}

#[derive(Deserialize)]
struct Released {
    saved: Vec<String>,
    #[serde(default)]
    failed: Vec<Failed>,
    #[serde(default)]
    unload_failed: Vec<Failed>,
}

#[derive(Deserialize)]
struct Failed {
    name: String,
    reason: String,
}

/// One `POST /gpu/release`. An error means the daemon gave no usable answer;
/// the swap reports it and goes on, because an agent is not worth less for a
/// failed save than for no save at all.
pub fn release(daemon: &DaemonAddress) -> Result<DaemonRelease, SwapError> {
    let body = serde_json::json!({ "wait_ms": WAIT_MS }).to_string();
    let resp = http::request_with_token(
        &daemon.host,
        daemon.port,
        "POST",
        "/gpu/release",
        Some(&body),
        daemon.token.as_deref(),
        SAVE_TIMEOUT,
    )?;
    let answer = |what: &str| {
        SwapError::Host(format!(
            "bloomery-daemon {what} (HTTP {}): {}",
            resp.status, resp.body
        ))
    };
    match resp.status {
        200 => {
            let done: Released = serde_json::from_str(&resp.body)
                .map_err(|_| answer("gave an answer this version cannot read"))?;
            let left: Vec<String> = done
                .failed
                .iter()
                .map(|f| format!("agent {} was not saved: {}", f.name, f.reason))
                .chain(
                    done.unload_failed
                        .iter()
                        .map(|f| format!("model {} did not unload: {}", f.name, f.reason)),
                )
                .collect();
            Ok(DaemonRelease::Done {
                saved: done.saved.len(),
                note: (!left.is_empty()).then(|| left.join("; ")),
            })
        }
        503 => {
            let busy: serde_json::Value = serde_json::from_str(&resp.body).unwrap_or_default();
            if busy["error"] != "pager_busy" {
                return Err(answer("refused"));
            }
            Ok(DaemonRelease::Busy(
                busy["busy_with"].as_str().map(str::to_string),
            ))
        }
        404 => Err(answer("is too old to save agents before a swap")),
        _ => Err(answer("refused")),
    }
}
