//! A `/v1` chat gets the room beside the agents on the card, if that is
//! enough for it.
//!
//! Its window used to be all that the card could give without them, so one
//! idle agent had the shortest chat refused (GPU run, Dec 31, 2026: 498 of
//! 572 chats). One geometry throughout: a token takes 56 KiB, so 1,024 of
//! them 56 MiB, and models 200.

mod common;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use bloomery_core::journal::{replay, Event};
use bloomery_daemon::pager::Pager;
use bloomery_daemon::test_support::dispatch_v1_fake;
use bloomery_substrate::fake::FakeSubstrate;
use common::pager::{fresh_dir, meta, pager_in, write_gguf};
use common::pager_weights::MIB;
use serde_json::json;

struct Card {
    pager: Mutex<Pager<FakeSubstrate>>,
    journal: std::path::PathBuf,
}

/// Models `a` and `b` on a card of `budget_mib`, as the daemon runs them.
fn card(name: &str, budget_mib: u64) -> Card {
    let dir = fresh_dir(&format!("bloomery-beside-agents-{name}"));
    let (mut p, journal, _) = pager_in(&dir, 32, Some(budget_mib * MIB));
    let now = Arc::new(AtomicU64::new(0));
    p.set_clock(Box::new(move || now.fetch_add(1, Ordering::Relaxed)));
    p.set_unload_idle_models(true);
    p.set_kept_chats(4);
    p.substrate_mut().set_replaces(true, true);
    for model in ["a", "b"] {
        let gguf = write_gguf(&dir, &format!("{model}.gguf"), model.as_bytes());
        p.register_model(model, &gguf, meta(200 * MIB), None)
            .unwrap();
    }
    Card {
        pager: Mutex::new(p),
        journal,
    }
}

impl Card {
    /// An agent of `tokens` that has talked, and so holds its context.
    fn agent(&self, model: &str, priority: u8, tokens: u32) -> String {
        let mut p = self.pager.lock().unwrap();
        let id = p.create_agent(model, priority, Some(tokens), 10_000);
        let id = id.unwrap().id;
        p.infer(&id, "hello", 16, None).unwrap();
        id
    }

    fn chat(&self, model: &str, text: &str, max_tokens: u32) -> (u16, String) {
        let body = json!({"model": model, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": text}]});
        let path = "/v1/chat/completions";
        dispatch_v1_fake(&self.pager, "POST", path, &body.to_string(), None)
    }

    fn is_resident(&self, id: &str) -> bool {
        let agents = self.pager.lock().unwrap().status().agents;
        agents.iter().any(|a| a.id == id && a.state == "resident")
    }

    fn events(&self) -> Vec<Event> {
        replay(&self.journal).unwrap()
    }
}

#[test]
fn chats_fit_beside_agents_of_any_priority_and_disturb_none() {
    for priority in [50, 100, 200] {
        let card = card(&format!("fits-{priority}"), 200 + 56 * 3);
        let agents = [
            card.agent("a", priority, 1024),
            card.agent("a", priority, 1024),
        ];
        for i in 0..5 {
            let (status, answer) = card.chat("a", &format!("question {i}"), 400);
            assert_eq!(status, 200, "{answer}");
        }
        for agent in &agents {
            assert!(card.is_resident(agent), "{priority}");
        }
        let events = card.events();
        let moved = |e: &&Event| matches!(e, Event::SchedulerDecision { evicted, .. } if !evicted.is_empty());
        assert_eq!(events.iter().find(moved), None);
    }
}

/// The window is all the room beside the agents, not just what this chat
/// needs, so that its next turns can go on in it.
#[test]
fn a_chat_gets_all_the_room_beside_the_agents() {
    let card = card("room", 200 + 56 * 3);
    card.agent("a", 100, 1024);
    assert_eq!(card.chat("a", "hi", 16).0, 200);
    let windows: Vec<u32> = card
        .events()
        .iter()
        .filter_map(|e| match e {
            Event::AgentCreated { window_tokens, .. } => Some(*window_tokens),
            _ => None,
        })
        .collect();
    assert_eq!(windows, [1024, 2048]);
}

#[test]
fn a_chat_that_needs_more_still_asks_for_the_agents_room() {
    let card = card("more", 200 + 56 * 2);
    let equal = card.agent("a", 100, 1024);
    // An agent of the same priority keeps its place until its time is over.
    let (status, answer) = card.chat("a", "hi", 1500);
    assert_eq!(status, 503, "{answer}");
    assert!(answer.contains("a retry can place it"), "{answer}");
    assert!(card.is_resident(&equal));
    // One of a lower priority goes at once.
    card.pager
        .lock()
        .unwrap()
        .remove_agent(&equal, "test")
        .unwrap();
    let lower = card.agent("a", 50, 1024);
    assert_eq!(card.chat("a", "hi", 1500).0, 200);
    assert!(!card.is_resident(&lower));
}

/// An idle model goes before an agent has to.
#[test]
fn an_idle_model_makes_room_beside_the_agents() {
    let card = card("idle-model", 400 + 56 * 2);
    assert_eq!(card.chat("b", "hi", 16).0, 200);
    let agent = card.agent("a", 100, 1024);
    assert_eq!(card.chat("a", "hi", 1500).0, 200);
    assert!(card.is_resident(&agent));
    let unloaded = |e: &Event| matches!(e, Event::ModelUnloaded { model } if model == "b");
    assert!(card.events().iter().any(unloaded));
}

/// Agents of both models are on the card, and chats with both are answered.
#[test]
fn two_models_with_agents_both_answer_chats() {
    let card = card("both", 400 + 56 * 3);
    let agents = [card.agent("a", 100, 1024), card.agent("b", 100, 1024)];
    for model in ["a", "b", "a", "b"] {
        let (status, answer) = card.chat(model, "hi", 400);
        assert_eq!(status, 200, "{model}: {answer}");
    }
    assert!(agents.iter().all(|agent| card.is_resident(agent)));
}

/// A large window is charged more beside its KV cache than a small one was
/// measured to take. Where only a window just large enough fits, the chat gets
/// that.
#[test]
fn a_window_just_large_enough_where_a_larger_one_would_not_fit() {
    let card = card("measured", 200 + 56 + 10 + 40);
    {
        let mut p = card.pager.lock().unwrap();
        p.set_ctx_overhead_bytes(50 * MIB);
        // Measured: 10 MiB beside the KV cache of 1,024 tokens.
        let device = Some(66 * MIB);
        p.substrate_mut().script_context_device_bytes(device);
    }
    let agent = card.agent("a", 100, 1024);
    card.pager
        .lock()
        .unwrap()
        .substrate_mut()
        .script_context_device_bytes(None);
    let (status, answer) = card.chat("a", "hi", 300);
    assert_eq!(status, 200, "{answer}");
    assert!(card.is_resident(&agent));
}
