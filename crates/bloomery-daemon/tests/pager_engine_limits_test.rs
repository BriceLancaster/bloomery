//! What an engine can hold whatever the card's memory allows
//! (`Pager::set_engine_limits`): Basalt keeps a fixed number of sessions, of
//! a fixed largest size. Memory is plentiful in every test here, so only
//! those limits can refuse. GPU-free.

mod common;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use bloomery_core::journal::{replay, Event};
use bloomery_daemon::pager::*;
use bloomery_substrate::fake::FakeSubstrate;
use common::pager::{fresh_dir, meta, pager_in, write_gguf};

struct Fixture {
    p: Pager<FakeSubstrate>,
    clock: Arc<AtomicU64>,
    journal: std::path::PathBuf,
}

fn fixture(name: &str, slots: u32) -> Fixture {
    let dir = fresh_dir(name);
    let (mut p, journal, _) = pager_in(&dir, 16, Some(1 << 40));
    let gguf = write_gguf(&dir, "fake.gguf", b"w");
    p.register_model("qwen", &gguf, meta(1000), None).unwrap();
    p.set_engine_limits(Some(slots), Some(2_000));
    p.set_time_share_quantum_ms(30_000);
    let clock = Arc::new(AtomicU64::new(0));
    let reads = Arc::clone(&clock);
    p.set_clock(Box::new(move || reads.load(Ordering::SeqCst)));
    Fixture { p, clock, journal }
}

impl Fixture {
    fn agent(&mut self, priority: u8) -> String {
        self.p
            .create_agent("qwen", priority, Some(1_000), 10_000)
            .unwrap()
            .id
    }

    fn infer(&mut self, id: &str) -> Result<(), PagerError> {
        self.p.infer(id, "hi", 16, None).map(|_| ())
    }

    fn state(&self, id: &str) -> &'static str {
        let agents = self.p.status().agents;
        agents.iter().find(|a| a.id == id).unwrap().state
    }
}

#[test]
fn a_second_agent_on_one_slot_is_told_when_to_come_back_and_then_gets_its_turn() {
    let mut f = fixture("bloomery-limits-turns", 1);
    let (a, b) = (f.agent(100), f.agent(100));
    f.infer(&a).unwrap();
    f.clock.store(1_000, Ordering::SeqCst);

    match f.infer(&b) {
        Err(PagerError::Refused {
            needed,
            free,
            max_placeable_tokens,
            retry_after_ms,
            ..
        }) => {
            assert!(free > needed, "memory is not what was missing");
            assert_eq!(max_placeable_tokens, Some(0), "no window helps");
            assert_eq!(retry_after_ms, Some(30_000));
        }
        other => panic!("expected Refused, got {other:?}"),
    }
    let said = replay(&f.journal).unwrap().into_iter().any(|e| {
        matches!(e, Event::Refusal { detail, .. } if detail.contains("all 1 engine slots are in use"))
    });
    assert!(said, "the journal must name the real reason");

    f.clock.store(31_000, Ordering::SeqCst);
    f.infer(&b).unwrap();
    assert_eq!((f.state(&a), f.state(&b)), ("suspended", "resident"));

    // The first one was saved, so it keeps its memory for its next turn.
    f.clock.store(62_000, Ordering::SeqCst);
    assert!(f.infer(&a).is_err());
    f.clock.store(92_000, Ordering::SeqCst);
    f.infer(&a).unwrap();
    let live: Vec<&str> = (1..20)
        .filter_map(|c| f.p.substrate().ctx_history(c))
        .collect();
    assert_eq!(live, ["hi\nhi"], "the agent lost its memory taking turns");
}

#[test]
fn a_more_important_agent_takes_the_slot_at_once() {
    let mut f = fixture("bloomery-limits-priority", 1);
    let (low, high) = (f.agent(50), f.agent(100));
    f.infer(&low).unwrap();
    f.infer(&high).unwrap();
    assert_eq!((f.state(&low), f.state(&high)), ("suspended", "resident"));
    // And the less important one has nothing to wait for.
    match f.infer(&low) {
        Err(PagerError::Refused { retry_after_ms, .. }) => assert_eq!(retry_after_ms, None),
        other => panic!("expected Refused, got {other:?}"),
    }
}

#[test]
fn agents_fill_every_slot_and_only_one_makes_way_for_the_next() {
    let mut f = fixture("bloomery-limits-fill", 2);
    let (a, b, c) = (f.agent(10), f.agent(20), f.agent(30));
    f.infer(&a).unwrap();
    f.infer(&b).unwrap();
    assert_eq!((f.state(&a), f.state(&b)), ("resident", "resident"));
    f.infer(&c).unwrap();
    assert_eq!((f.state(&a), f.state(&b)), ("suspended", "resident"));
}

#[test]
fn a_window_never_exceeds_what_the_engine_was_started_with() {
    let mut f = fixture("bloomery-limits-window", 1);
    let info = f.p.create_agent("qwen", 100, None, 10_000).unwrap();
    assert_eq!(info.window_tokens, 2_000);
    assert_eq!(info.bound_by, "engine_window");
    // A caller's smaller cap still names itself.
    let info = f.p.create_agent("qwen", 100, Some(500), 10_000).unwrap();
    assert_eq!(
        (info.window_tokens, info.bound_by.as_str()),
        (500, "user_cap")
    );
}

#[test]
fn without_engine_limits_only_memory_counts() {
    let mut f = fixture("bloomery-limits-none", 1);
    f.p.set_engine_limits(None, None);
    let ids: Vec<String> = (0..3).map(|_| f.agent(100)).collect();
    for id in &ids {
        f.infer(id).unwrap();
        assert_eq!(f.state(id), "resident");
    }
}
