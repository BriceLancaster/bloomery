//! An agent whose context vanished with its engine, or could not be saved,
//! on a substrate that lists the tokens its contexts hold: the next context
//! reads them again, and nobody has to be told. GPU-free, against
//! `FakeSubstrate`, whose tokens are the bytes of the conversation.

mod common;

use std::path::{Path, PathBuf};

use bloomery_core::journal::{replay, Event};
use bloomery_daemon::pager::*;
use bloomery_substrate::{fake::FakeSubstrate, SESSION_GONE};
use common::pager::{fresh_dir, meta, pager_in, write_gguf};

const MEMORY: &str = "remember HERON";
const QUESTION: &str = "which word?";
const BOTH: &str = "remember HERON\nwhich word?";

/// One resident agent that was told [`MEMORY`], with room for just the one.
fn setup(name: &str) -> (Pager<FakeSubstrate>, PathBuf, String) {
    let dir = fresh_dir(name);
    let (mut p, journal, _) = pager_in(&dir, 8, Some(57_344 * 1_500));
    p.substrate_mut().enable_token_log(true);
    let gguf = write_gguf(&dir, "fake.gguf", b"w");
    p.register_model("qwen", &gguf, meta(1000), None).unwrap();
    let id = p.create_agent("qwen", 100, Some(1_000), 10_000).unwrap().id;
    p.infer(&id, MEMORY, 16, None).unwrap();
    (p, journal, id)
}

/// What the newest context holds.
fn history(p: &Pager<FakeSubstrate>) -> &str {
    (1..20)
        .rev()
        .find_map(|c| p.substrate().ctx_history(c))
        .unwrap()
}

fn state(p: &Pager<FakeSubstrate>, id: &str) -> (&'static str, bool) {
    let status = p.status();
    let a = status.agents.iter().find(|a| a.id == id).unwrap();
    (a.state, a.memory_lost)
}

fn degraded(journal: &Path, what: &str) -> usize {
    let events = replay(journal).unwrap();
    let says = |e: &&Event| matches!(e, Event::Degraded { reason } if reason.contains(what));
    events.iter().filter(says).count()
}

fn assert_lost<T: std::fmt::Debug>(r: Result<T, PagerError>, id: &str) {
    match r {
        Err(PagerError::AgentMemoryLost(lost)) => assert_eq!(lost, id),
        other => panic!("expected AgentMemoryLost, got {other:?}"),
    }
}

#[test]
fn a_dead_engine_costs_no_memory_and_no_refusal() {
    let (mut p, journal, a) = setup("bloomery-tokens-crash");
    p.substrate_mut().lose_contexts();
    p.infer(&a, QUESTION, 16, None).unwrap();
    assert_eq!(history(&p), BOTH);
    assert_eq!(degraded(&journal, "nothing is lost"), 1);
    assert_eq!(degraded(&journal, "re-prefilled 14 tokens"), 1);

    // And it can happen again.
    p.substrate_mut().lose_contexts();
    p.infer(&a, "sure?", 16, None).unwrap();
    assert_eq!(history(&p), format!("{BOTH}\nsure?"));
}

/// The loss is noticed while another agent, a release or an unload needs it
/// gone. The agent is then as good as saved.
#[test]
fn whoever_notices_the_dead_context_the_agent_keeps_its_memory() {
    type Notice = fn(&mut Pager<FakeSubstrate>, &str);
    let notices: [(&str, Notice); 4] = [
        ("other", |p, _| {
            let b = p.create_agent("qwen", 100, Some(1_000), 10_000).unwrap();
            p.infer(&b.id, "hi", 16, None).unwrap();
            p.remove_agent(&b.id, "test").unwrap();
        }),
        ("release", |p, a| {
            let released = p.release_gpu().unwrap();
            assert_eq!(released.saved, [a]);
            assert_eq!(released.failed, []);
        }),
        ("unload", |p, _| p.unload_model("qwen").unwrap()),
        ("suspend", |p, a| p.suspend(a).unwrap()),
    ];
    for (name, notice) in notices {
        let (mut p, _, a) = setup(&format!("bloomery-tokens-{name}"));
        p.substrate_mut().lose_contexts();
        notice(&mut p, &a);
        assert_eq!(state(&p, &a), ("suspended", false), "{name}");
        p.resume(&a).unwrap();
        p.infer(&a, QUESTION, 16, None).unwrap();
        assert_eq!(history(&p), BOTH, "{name}");
    }
}

#[test]
fn an_image_that_cannot_be_saved_leaves_the_tokens() {
    let (mut p, journal, a) = setup("bloomery-tokens-save");
    p.substrate_mut().fail_next_save_state("disk is full");
    p.suspend(&a).unwrap();
    assert_eq!(p.status().resident_kv_bytes, 0);
    assert_eq!(degraded(&journal, "without an image"), 1);
    p.infer(&a, QUESTION, 16, None).unwrap();
    assert_eq!(history(&p), BOTH);
}

/// The engine is not back yet: the request fails, and the next one still
/// finds everything.
#[test]
fn an_engine_that_is_still_down_does_not_use_the_tokens_up() {
    let (mut p, _, a) = setup("bloomery-tokens-down");
    p.substrate_mut().lose_contexts();
    p.substrate_mut().fail_contexts_until_reload(false);
    assert!(matches!(
        p.infer(&a, QUESTION, 16, None),
        Err(PagerError::Substrate(_))
    ));
    let (mut p, _, a) = setup("bloomery-tokens-down-again");
    p.substrate_mut().lose_contexts();
    p.substrate_mut().fail_next_prefill(SESSION_GONE);
    assert!(matches!(
        p.infer(&a, QUESTION, 16, None),
        Err(PagerError::Substrate(_))
    ));
    assert_eq!(state(&p, &a), ("suspended", false));
    p.infer(&a, QUESTION, 16, None).unwrap();
    assert_eq!(history(&p), BOTH);
}

/// Tokens that do not bring the conversation back leave the agent without
/// one, and it is told so, once.
#[test]
fn tokens_that_fail_are_a_loss_that_is_said_once() {
    let (mut p, _, a) = setup("bloomery-tokens-fail");
    p.substrate_mut().lose_contexts();
    p.substrate_mut()
        .fail_next_prefill("a token outside the vocabulary");
    assert_lost(p.infer(&a, QUESTION, 16, None), &a);
    p.infer(&a, "hello again", 16, None).unwrap();
    assert_eq!(history(&p), "hello again");
}
