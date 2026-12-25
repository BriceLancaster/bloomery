//! The last `/status` the pager published, readable without its lock.
//!
//! `GET /status` used to take the pager's one mutex, which inference holds
//! for the whole of a generation. Under load it queued behind every infer in
//! line: kvpress (Dec 25, 2026) saw 40 answers in 19 minutes, with one gap
//! of 7 minutes, so the pager was least visible exactly when it was under
//! pressure.
//!
//! The pager now publishes its [`StatusReport`](super::StatusReport) here
//! at the moments that change what a reader would want to know — just
//! before a generation starts, just after it ends — and every time `/status`
//! does get the lock. When the lock is busy, `/status` answers from here
//! instead, marked `stale` with the snapshot's age and what the pager was
//! doing, rather than waiting. A stale answer is labelled as one: it never
//! reads as a fresh one (law 5's spirit: say what was measured, and when).

use std::sync::{Mutex, PoisonError};
use std::time::Instant;

use serde_json::Value;

/// One published snapshot.
#[derive(Debug, Clone)]
pub struct StatusSnapshot {
    /// The report, already serialized: what `/status` would have served.
    pub report: Value,
    /// When it was taken, for the `snapshot_age_ms` a stale answer carries.
    pub taken: Instant,
    /// What the pager was doing when it published, e.g. `"infer a3"`, or
    /// `None` between operations.
    pub activity: Option<String>,
}

/// The shared slot `/status` reads when the pager's lock is busy.
///
/// Its own small mutex is only ever held to copy a snapshot in or out, never
/// across any pager work, so reading it cannot wait on inference.
#[derive(Debug, Default)]
pub struct StatusBoard {
    slot: Mutex<Option<StatusSnapshot>>,
}

impl StatusBoard {
    /// Replaces the published snapshot.
    pub fn publish(&self, report: Value, activity: Option<String>) {
        let snapshot = StatusSnapshot {
            report,
            taken: Instant::now(),
            activity,
        };
        // A panic elsewhere while this tiny lock was held cannot have left a
        // half-written `Option`, so poison is ignored rather than spread.
        *self.slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(snapshot);
    }

    /// The last published snapshot, or `None` before the first one.
    pub fn latest(&self) -> Option<StatusSnapshot> {
        self.slot
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}
