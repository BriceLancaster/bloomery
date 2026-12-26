//! `POST /gpu/release`: `bloomery-swap` asks for the agents to be saved
//! before it stops the engine they live in (`pager::release`).
//!
//! | answer | meaning |
//! |---|---|
//! | 200 `{saved, failed, unloaded, unload_failed}` | the pager let go of what it could |
//! | 503 `{error: "pager_busy", busy_with}` | a reply is still running; ask again |
//!
//! The route deliberately does not pass the GPU-swap gate. The caller holds
//! the swap lock, and waiting for it here would wait for the caller.

use std::sync::{Mutex, TryLockError};
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::json;

use bloomery_substrate::Substrate;

use super::{bad_request, map_error, poisoned, ApiResult};
use crate::pager::{Pager, StatusBoard};

const POLL: Duration = Duration::from_millis(20);

/// The longest one request may wait. A caller that is willing to wait longer
/// asks again, so it can also change its mind.
const MAX_WAIT_MS: u64 = 10_000;

#[derive(Debug, Default, Deserialize)]
struct ReleaseBody {
    /// How long to wait for a running reply before answering `pager_busy`.
    #[serde(default)]
    wait_ms: u64,
}

pub(super) fn release<S: Substrate>(
    pager: &Mutex<Pager<S>>,
    board: Option<&StatusBoard>,
    body: &str,
) -> ApiResult {
    let body = if body.trim().is_empty() {
        ReleaseBody::default()
    } else {
        match serde_json::from_str::<ReleaseBody>(body) {
            Ok(body) => body,
            Err(e) => return bad_request(e),
        }
    };
    let deadline = Instant::now() + Duration::from_millis(body.wait_ms.min(MAX_WAIT_MS));
    let mut guard = loop {
        match pager.try_lock() {
            Ok(guard) => break guard,
            Err(TryLockError::Poisoned(_)) => return poisoned(),
            Err(TryLockError::WouldBlock) if Instant::now() < deadline => std::thread::sleep(POLL),
            Err(TryLockError::WouldBlock) => {
                let busy_with = board.and_then(StatusBoard::latest).and_then(|s| s.activity);
                return (
                    503,
                    Some(json!({"error": "pager_busy", "busy_with": busy_with})),
                );
            }
        }
    };
    match guard.release_gpu() {
        Ok(done) => (
            200,
            Some(serde_json::to_value(done).expect("GpuRelease serializes")),
        ),
        Err(e) => map_error(&e),
    }
}
