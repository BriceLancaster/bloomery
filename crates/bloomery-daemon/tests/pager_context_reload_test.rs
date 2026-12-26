//! A context that cannot be allocated on a card no agent is using.
//!
//! GPU run, Dec 25, 2026: contexts that failed while a ComfyUI swap filled
//! the card kept failing after it left, with 4.6 GB free, until the model
//! was unloaded by hand.

mod common;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use bloomery_core::journal::{replay, Event};
use bloomery_daemon::pager::Pager;
use bloomery_substrate::fake::FakeSubstrate;
use common::pager::{fresh_dir, meta, pager_in, write_gguf};

const MIB: u64 = 1024 * 1024;

fn pager(tag: &str) -> (Pager<FakeSubstrate>, std::path::PathBuf) {
    let dir = fresh_dir(tag);
    let (mut p, journal, _) = pager_in(&dir, 8, Some(1024 * MIB));
    let gguf = write_gguf(&dir, "qwen.gguf", b"weights");
    p.register_model("qwen", &gguf, meta(200 * MIB), None)
        .unwrap();
    p.substrate_mut().set_reload_recovers_contexts(true);
    (p, journal)
}

fn agent(p: &mut Pager<FakeSubstrate>) -> String {
    p.create_agent("qwen", 50, Some(1024), 10_000).unwrap().id
}

fn loads(p: &Pager<FakeSubstrate>) -> usize {
    p.substrate().load_n_gpu_layers().len()
}

/// An agent with a conversation, suspended, on a loaded model whose next
/// contexts fail.
fn suspended_then_stuck(p: &mut Pager<FakeSubstrate>) -> String {
    let id = agent(p);
    p.infer(&id, "remember me", 16, None).unwrap();
    p.suspend(&id).unwrap();
    p.substrate_mut().fail_contexts_until_reload(true);
    id
}

#[test]
fn a_stuck_model_is_reloaded_once_and_the_conversation_survives() {
    let (mut p, journal) = pager("bloomery-ctx-reload");
    let id = suspended_then_stuck(&mut p);
    p.infer(&id, "still there?", 16, None).unwrap();
    assert_eq!(loads(&p), 2);
    let history = p.substrate().ctx_history(2).unwrap();
    assert!(history.contains("remember me"), "{history}");
    let events = replay(&journal).unwrap();
    assert!(events.iter().any(|e| matches!(e,
        Event::Degraded { reason } if reason.contains("reloading qwen"))));
}

#[test]
fn a_model_another_agent_is_using_is_not_reloaded() {
    let (mut p, _) = pager("bloomery-ctx-reload-busy");
    let resident = agent(&mut p);
    p.infer(&resident, "hello", 16, None).unwrap();
    let id = agent(&mut p);
    p.substrate_mut().fail_contexts_until_reload(true);
    assert!(p.infer(&id, "hello", 16, None).is_err());
    assert_eq!(loads(&p), 1);
    p.infer(&resident, "still resident", 16, None).unwrap();
}

/// Weights that were loaded for this very call are as fresh as they get.
#[test]
fn a_model_just_loaded_is_not_loaded_again() {
    let (mut p, _) = pager("bloomery-ctx-reload-cold");
    p.substrate_mut().fail_contexts_until_reload(false);
    let id = agent(&mut p);
    assert!(p.infer(&id, "hello", 16, None).is_err());
    assert_eq!(loads(&p), 1);
}

/// A failure that reloading does not cure must not cost a load per request.
#[test]
fn a_reload_that_did_not_help_is_not_repeated_at_once() {
    let (mut p, _) = pager("bloomery-ctx-reload-limit");
    let clock = Arc::new(AtomicU64::new(0));
    let t = Arc::clone(&clock);
    p.set_clock(Box::new(move || t.load(Ordering::SeqCst)));
    let id = suspended_then_stuck(&mut p);
    p.substrate_mut().fail_contexts_until_reload(false);
    assert!(p.infer(&id, "hello", 16, None).is_err());
    assert!(p.infer(&id, "hello", 16, None).is_err());
    assert_eq!(loads(&p), 2, "the second call came at once");
    clock.store(10_000, Ordering::SeqCst);
    p.substrate_mut().fail_contexts_until_reload(true);
    p.infer(&id, "hello", 16, None).unwrap();
    assert_eq!(loads(&p), 3);
}

/// Basalt answers a refused session for reasons a restart would not cure,
/// and a restart costs it minutes.
#[test]
fn a_substrate_that_does_not_ask_for_it_is_not_reloaded() {
    let (mut p, _) = pager("bloomery-ctx-reload-optin");
    p.substrate_mut().set_reload_recovers_contexts(false);
    let id = suspended_then_stuck(&mut p);
    assert!(p.infer(&id, "hello", 16, None).is_err());
    assert_eq!(loads(&p), 1);
}
