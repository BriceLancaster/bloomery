//! A context that vanished with its engine (`pager::memory_loss`): the agent
//! hears of it exactly once, then starts empty, and nothing it held stays
//! reserved. GPU-free, against `FakeSubstrate::lose_contexts`.

mod common;

use bloomery_core::journal::{replay, Event};
use bloomery_daemon::pager::*;
use bloomery_substrate::fake::FakeSubstrate;
use common::pager::{fresh_dir, meta, pager_in, write_gguf};

/// One agent's reservation at a 1,000-token window (57,344 B per token).
const AGENT_BYTES: u64 = 57_344 * 1_000;

/// A pager with room for exactly `agents` agents of 1,000 tokens.
fn pager_for(name: &str, agents: u64) -> (Pager<FakeSubstrate>, std::path::PathBuf) {
    let dir = fresh_dir(name);
    let room = AGENT_BYTES * agents + AGENT_BYTES / 2;
    let (mut p, jpath, _) = pager_in(&dir, 8, Some(room));
    let gguf = write_gguf(&dir, "fake.gguf", b"w");
    p.register_model("qwen", &gguf, meta(1000), None).unwrap();
    (p, jpath)
}

fn agent(p: &mut Pager<FakeSubstrate>) -> String {
    p.create_agent("qwen", 100, Some(1_000), 10_000).unwrap().id
}

fn state(p: &Pager<FakeSubstrate>, id: &str) -> (&'static str, bool) {
    let status = p.status();
    let a = status.agents.iter().find(|a| a.id == id).unwrap();
    (a.state, a.memory_lost)
}

fn assert_lost<T: std::fmt::Debug>(r: Result<T, PagerError>, id: &str) {
    match r {
        Err(PagerError::AgentMemoryLost(lost)) => assert_eq!(lost, id),
        other => panic!("expected AgentMemoryLost, got {other:?}"),
    }
}

#[test]
fn the_next_request_is_refused_once_and_the_one_after_starts_empty() {
    let (mut p, jpath) = pager_for("bloomery-loss-once", 1);
    let a = agent(&mut p);
    p.infer(&a, "remember HERON", 16, None).unwrap();
    let spent = p.status().agents[0].budget_spent;
    p.substrate_mut().lose_contexts();

    assert_lost(p.infer(&a, "which word?", 16, None), &a);
    assert_eq!(state(&p, &a), ("fresh", false));
    assert_eq!(p.status().resident_kv_bytes, 0, "nothing stays reserved");
    assert_eq!(p.status().agents[0].budget_spent, spent, "nothing charged");

    p.infer(&a, "hello again", 16, None).unwrap();
    let history: Vec<_> = (1..9)
        .filter_map(|c| p.substrate().ctx_history(c))
        .collect();
    assert_eq!(history, ["hello again"], "the agent starts empty");

    let said = replay(&jpath)
        .unwrap()
        .into_iter()
        .filter(|e| matches!(e, Event::Degraded { reason } if reason.contains("memory is lost")))
        .count();
    assert_eq!(said, 1);
}

#[test]
fn a_lost_agent_can_be_deleted_at_once() {
    let (mut p, _) = pager_for("bloomery-loss-delete", 1);
    let a = agent(&mut p);
    p.infer(&a, "hi", 16, None).unwrap();
    p.substrate_mut().lose_contexts();
    p.remove_agent(&a, "test").unwrap();
    assert!(p.status().agents.is_empty());
}

/// Suspending a lost agent is the request that hears of it: `Ok` would say
/// that the memory is safely parked.
#[test]
fn suspend_reports_the_loss_and_then_the_agent_starts_empty() {
    let (mut p, _) = pager_for("bloomery-loss-suspend", 1);
    let a = agent(&mut p);
    p.infer(&a, "hi", 16, None).unwrap();
    p.substrate_mut().lose_contexts();
    assert_lost(p.suspend(&a), &a);
    p.infer(&a, "hello", 16, None).unwrap();
}

/// The live fault: two dead agents kept their memory reserved, and every new
/// agent was refused until the daemon restarted.
#[test]
fn dead_agents_make_room_for_a_new_one_and_still_hear_of_the_loss() {
    let (mut p, _) = pager_for("bloomery-loss-room", 2);
    let (a, b, c) = (agent(&mut p), agent(&mut p), agent(&mut p));
    p.infer(&a, "one", 16, None).unwrap();
    p.infer(&b, "two", 16, None).unwrap();
    assert!(
        matches!(p.infer(&c, "x", 16, None), Err(PagerError::Refused { .. })),
        "live agents keep their room"
    );
    p.substrate_mut().lose_contexts();

    p.infer(&c, "three", 16, None).unwrap();
    assert_eq!(state(&p, &a), ("fresh", true));
    assert_eq!(state(&p, &b), ("fresh", true));
    assert_lost(p.infer(&a, "which word?", 16, None), &a);
    assert_lost(p.resume(&b), &b);
    assert_eq!(state(&p, &a), ("fresh", false));
}

/// A suspended agent's memory is an image in the daemon, not a session.
#[test]
fn a_suspended_agent_keeps_its_memory() {
    let (mut p, _) = pager_for("bloomery-loss-suspended", 1);
    let a = agent(&mut p);
    p.infer(&a, "remember HERON", 16, None).unwrap();
    p.suspend(&a).unwrap();
    p.substrate_mut().lose_contexts();
    p.infer(&a, "which word?", 16, None).unwrap();
    assert_eq!(
        p.substrate().ctx_history(2),
        Some("remember HERON\nwhich word?")
    );
}

/// No conversation was in it, so there is nothing to refuse for.
#[test]
fn a_context_that_held_nothing_is_replaced_without_an_error() {
    let (mut p, _) = pager_for("bloomery-loss-empty", 1);
    let a = agent(&mut p);
    p.resume(&a).unwrap();
    p.substrate_mut().lose_contexts();
    p.infer(&a, "hi", 16, None).unwrap();
}

/// Unloading is not the agent's own request, so the loss waits for one.
#[test]
fn unloading_the_model_leaves_the_loss_for_the_agent_to_hear() {
    let (mut p, _) = pager_for("bloomery-loss-unload", 1);
    let a = agent(&mut p);
    p.infer(&a, "hi", 16, None).unwrap();
    p.substrate_mut().lose_contexts();
    p.unload_model("qwen").unwrap();
    assert_eq!(state(&p, &a), ("fresh", true));
    assert_lost(p.infer(&a, "which word?", 16, None), &a);
}
