//! Timed priority (`pager::priority_hold`): an agent's KV keeps its priority
//! for `priority_hold_secs` after its last use, then the priority lapses.
//!
//! Same geometry and budget shape as `pager_timeshare_test.rs`: weights
//! 200 MiB, one 1024-token context of 56 MiB, budget 270 MiB, so exactly one
//! agent fits and every second one has to take the first one's room or be
//! refused. A deterministic clock drives every case.

mod common;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use bloomery_core::journal::{replay, Event};
use bloomery_daemon::pager::*;
use common::pager::{fresh_dir, meta, pager_in, write_gguf};

const MIB: u64 = 1024 * 1024;
const WINDOW_CAP: u32 = 1024;
const WEIGHTS: u64 = 200 * MIB;
const BUDGET: u64 = 270 * MIB;
const HOLD_MS: u64 = 120_000;

fn clocked_pager(
    dir: &std::path::Path,
    hold: Option<u64>,
    after: u8,
) -> (
    bloomery_daemon::pager::Pager<bloomery_substrate::fake::FakeSubstrate>,
    std::path::PathBuf,
    Arc<AtomicU64>,
) {
    let clock = Arc::new(AtomicU64::new(0));
    let (mut p, jpath, _) = pager_in(dir, 4, Some(BUDGET));
    let c = Arc::clone(&clock);
    p.set_clock(Box::new(move || c.load(Ordering::SeqCst)));
    p.set_time_share_quantum_ms(30_000);
    p.set_priority_hold(hold, after);
    let gguf = write_gguf(dir, "qwen.gguf", b"weights");
    p.register_model("qwen", &gguf, meta(WEIGHTS), None)
        .unwrap();
    (p, jpath, clock)
}

fn evicted(jpath: &std::path::Path, id: &str) -> bool {
    replay(jpath).unwrap().iter().any(|e| {
        matches!(e, Event::SchedulerDecision { evicted, .. } if evicted.iter().any(|v| v == id))
    })
}

/// The tool-call case: a1 pauses for longer than the time-share quantum. Off,
/// an equal-priority peer takes a1's context once the quantum has passed;
/// on, a1 is held and the peer is refused until the hold runs out.
#[test]
fn a_held_agent_survives_the_time_share_quantum() {
    let dir = fresh_dir("bloomery-hold-survives-quantum");
    let (mut p, jpath, clock) = clocked_pager(&dir, Some(HOLD_MS), 0);
    let a1 = p
        .create_agent("qwen", 100, Some(WINDOW_CAP), 10_000)
        .unwrap();
    let a2 = p
        .create_agent("qwen", 100, Some(WINDOW_CAP), 10_000)
        .unwrap();
    p.infer(&a1.id, "start a tool call", 16, None).unwrap();

    assert!(matches!(
        p.infer(&a2.id, "first try", 16, None),
        Err(PagerError::Refused { .. })
    ));
    // Past the 30 s quantum, inside the 120 s hold.
    clock.store(60_000, Ordering::SeqCst);
    assert!(
        matches!(
            p.infer(&a2.id, "after the quantum", 16, None),
            Err(PagerError::Refused { .. })
        ),
        "a1 is inside its hold, so the time-share must not take it"
    );
    assert!(!evicted(&jpath, &a1.id));
    let a1_row = p
        .status()
        .agents
        .into_iter()
        .find(|a| a.id == a1.id)
        .unwrap();
    assert_eq!(a1_row.effective_priority, 100);
}

/// Control: with timed priority off, the same sequence time-shares a1 out
/// after the quantum, exactly as before this feature existed.
#[test]
fn with_the_hold_off_the_time_share_takes_the_paused_agent() {
    let dir = fresh_dir("bloomery-hold-off");
    let (mut p, jpath, clock) = clocked_pager(&dir, None, 0);
    let a1 = p
        .create_agent("qwen", 100, Some(WINDOW_CAP), 10_000)
        .unwrap();
    let a2 = p
        .create_agent("qwen", 100, Some(WINDOW_CAP), 10_000)
        .unwrap();
    p.infer(&a1.id, "start a tool call", 16, None).unwrap();
    assert!(p.infer(&a2.id, "first try", 16, None).is_err());
    clock.store(60_000, Ordering::SeqCst);
    p.infer(&a2.id, "after the quantum", 16, None).unwrap();
    assert!(evicted(&jpath, &a1.id));
}

/// After the hold, a1's priority lapses to `priority_after_hold`, so a
/// request of any higher priority takes its room straight away — even one
/// below a1's own priority, which could never have evicted it before.
#[test]
fn after_the_hold_the_priority_lapses() {
    let dir = fresh_dir("bloomery-hold-lapses");
    let (mut p, jpath, clock) = clocked_pager(&dir, Some(HOLD_MS), 0);
    let a1 = p
        .create_agent("qwen", 200, Some(WINDOW_CAP), 10_000)
        .unwrap();
    let low = p
        .create_agent("qwen", 10, Some(WINDOW_CAP), 10_000)
        .unwrap();
    p.infer(&a1.id, "work", 16, None).unwrap();

    clock.store(HOLD_MS - 1, Ordering::SeqCst);
    assert!(
        p.infer(&low.id, "inside the hold", 16, None).is_err(),
        "inside the hold a1 plans at 200, which 10 cannot evict"
    );

    clock.store(HOLD_MS, Ordering::SeqCst);
    let a1_row = p
        .status()
        .agents
        .into_iter()
        .find(|a| a.id == a1.id)
        .unwrap();
    assert_eq!(a1_row.effective_priority, 0);
    assert_eq!(
        a1_row.priority, 200,
        "the agent's own priority is unchanged"
    );
    p.infer(&low.id, "after the hold", 16, None)
        .expect("a1's lapsed priority 0 is below 10, so a1 is evicted");
    assert!(evicted(&jpath, &a1.id));
}

/// A completed inference starts a fresh hold.
#[test]
fn every_use_restarts_the_hold() {
    let dir = fresh_dir("bloomery-hold-restarts");
    let (mut p, _, clock) = clocked_pager(&dir, Some(HOLD_MS), 0);
    let a1 = p
        .create_agent("qwen", 200, Some(WINDOW_CAP), 10_000)
        .unwrap();
    let low = p
        .create_agent("qwen", 10, Some(WINDOW_CAP), 10_000)
        .unwrap();
    p.infer(&a1.id, "work", 16, None).unwrap();
    clock.store(HOLD_MS - 10, Ordering::SeqCst);
    p.infer(&a1.id, "more work", 16, None).unwrap();
    clock.store(HOLD_MS + 10, Ordering::SeqCst);
    assert!(
        p.infer(&low.id, "too soon", 16, None).is_err(),
        "a1 last ran at {} ms, so it is still held at {} ms",
        HOLD_MS - 10,
        HOLD_MS + 10
    );
}

/// `priority_after_hold` never raises an agent: a priority-5 agent with a
/// floor of 50 stays at 5.
#[test]
fn the_lapsed_priority_never_exceeds_the_agents_own() {
    let dir = fresh_dir("bloomery-hold-floor");
    let (mut p, _, clock) = clocked_pager(&dir, Some(HOLD_MS), 50);
    let a1 = p.create_agent("qwen", 5, Some(WINDOW_CAP), 10_000).unwrap();
    p.infer(&a1.id, "work", 16, None).unwrap();
    clock.store(HOLD_MS * 2, Ordering::SeqCst);
    let a1_row = p
        .status()
        .agents
        .into_iter()
        .find(|a| a.id == a1.id)
        .unwrap();
    assert_eq!(a1_row.effective_priority, 5);
}
