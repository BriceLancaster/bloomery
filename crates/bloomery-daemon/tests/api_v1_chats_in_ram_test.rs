//! A finished `/v1` chat that has to leave the card waits for its next turn
//! in RAM (`pager::reuse`).
//!
//! The card holds one context here, as it does with windows as large as fit,
//! and a token takes one byte, in RAM as well. GPU-free, against a
//! `FakeSubstrate` whose tokens are the bytes of what it was sent.

mod common;

use std::path::PathBuf;
use std::sync::Mutex;

use bloomery_core::journal::{replay, Event, PagerOpKind};
use bloomery_daemon::pager::Pager;
use bloomery_daemon::test_support::dispatch_v1_fake;
use bloomery_substrate::fake::FakeSubstrate;
use common::pager::{fresh_dir, meta, pager_in, write_gguf};
use common::pager_weights::MIB;
use serde_json::{json, Value};

struct Daemon {
    pager: Mutex<Pager<FakeSubstrate>>,
    dir: PathBuf,
    journal: PathBuf,
}

/// Models `m` and `other`, and `ram` bytes for images.
fn daemon(name: &str, ram: u64) -> Daemon {
    let dir = fresh_dir(&format!("bloomery-chats-in-ram-{name}"));
    let (mut p, journal, _) = pager_in(&dir, 60, Some(150 * MIB));
    p.set_ctx_overhead_bytes(100 * MIB);
    p.set_kept_chats(4);
    p.set_image_ram_bytes(ram);
    let s = p.substrate_mut();
    s.enable_token_log(true);
    s.set_chat_format(true);
    s.set_replaces(true, true);
    for model in ["m", "other"] {
        let gguf = write_gguf(&dir, &format!("{model}.gguf"), model.as_bytes());
        p.register_model(model, &gguf, meta(1), None).unwrap();
        p.set_kv_per_token_bytes(model, Some(1)).unwrap();
    }
    Daemon {
        pager: Mutex::new(p),
        dir,
        journal,
    }
}

/// Turn `turn` of chat `name`: it opens with 500 bytes of its own.
fn messages(name: &str, turn: usize) -> Value {
    let first = json!({"role": "user", "content": name.repeat(500)});
    let more = (1..=turn).flat_map(|n| {
        [
            json!({"role": "assistant", "content": "ok"}),
            json!({"role": "user", "content": format!("question {n}")}),
        ]
    });
    std::iter::once(first).chain(more).collect()
}

impl Daemon {
    fn pager(&self) -> std::sync::MutexGuard<'_, Pager<FakeSubstrate>> {
        self.pager.lock().unwrap()
    }

    fn post(&self, model: &str, name: &str, turn: usize) -> (u16, Value) {
        let body = json!({"model": model, "messages": messages(name, turn), "max_tokens": 16});
        let path = "/v1/chat/completions";
        let (status, answer) = dispatch_v1_fake(&self.pager, "POST", path, &body.to_string(), None);
        (status, serde_json::from_str(&answer).unwrap())
    }

    /// How much of the turn's prompt was there already.
    fn chat(&self, name: &str, turn: usize) -> u64 {
        let (status, answer) = self.post("m", name, turn);
        assert_eq!(status, 200, "{answer}");
        let details = &answer["usage"]["prompt_tokens_details"];
        details["cached_tokens"].as_u64().unwrap()
    }

    fn agent(&self) -> String {
        let mut p = self.pager();
        let id = p.create_agent("m", 100, Some(1024), 10_000).unwrap().id;
        p.infer(&id, &"a".repeat(400), 8, None).unwrap();
        id
    }

    /// The states of the kept chats.
    fn kept(&self) -> Vec<&'static str> {
        let agents = self.pager().status().agents;
        let mut kept: Vec<_> = agents
            .iter()
            .filter(|a| a.kept_chat)
            .map(|a| a.state)
            .collect();
        kept.sort();
        kept
    }

    fn ops(&self, op: PagerOpKind) -> Vec<String> {
        let events = replay(&self.journal).unwrap().into_iter();
        let tiers = events.filter_map(|e| match e {
            Event::PagerOp {
                op: of, image_tier, ..
            } if of == op => Some(image_tier),
            _ => None,
        });
        tiers.collect()
    }

    fn files(&self) -> usize {
        let files = std::fs::read_dir(self.dir.join("img")).unwrap();
        files.count()
    }
}

/// The comparison of Dec 31, 2026: each switch read the whole chat again.
#[test]
fn chats_taken_in_turns_are_not_read_again() {
    let d = daemon("turns", u64::MAX);
    for name in ["a", "b", "c", "d"] {
        assert_eq!(d.chat(name, 0), 0);
    }
    assert_eq!(
        d.kept(),
        ["resident", "suspended", "suspended", "suspended"]
    );
    for turn in 1..=3 {
        for name in ["a", "b", "c", "d"] {
            let cached = d.chat(name, turn);
            assert!(cached >= 500, "{name} {turn}: {cached}");
        }
    }
    assert!(d
        .ops(PagerOpKind::EvictSave)
        .iter()
        .all(|tier| tier == "ram"));
    assert_eq!(d.ops(PagerOpKind::ResumeLoad).len(), 12);
    assert_eq!(d.files(), 0, "none of it goes to the disk");
}

#[test]
fn the_oldest_chats_go_when_ram_or_their_number_is_at_its_limit() {
    // Two chats of about 540 bytes.
    let d = daemon("limit", 1_200);
    for name in ["a", "b", "c", "d"] {
        d.chat(name, 0);
    }
    assert_eq!(d.kept(), ["resident", "suspended", "suspended"]);
    assert_eq!(d.chat("a", 1), 0, "it was the oldest");
    assert!(d.chat("d", 1) >= 500);

    let d = daemon("number", u64::MAX);
    d.pager().set_kept_chats(2);
    for name in ["a", "b", "c"] {
        d.chat(name, 0);
    }
    assert_eq!(d.kept(), ["resident", "suspended"]);
    assert_eq!((d.chat("a", 1), d.files()), (0, 0));

    // Too little for any: then nothing is saved only to be thrown away.
    let d = daemon("none", 300);
    d.chat("a", 0);
    d.chat("b", 0);
    assert_eq!(d.kept(), ["resident"]);
    assert!(d.ops(PagerOpKind::EvictSave).is_empty());
}

/// An agent's image is worth more: nobody else has its conversation.
#[test]
fn chats_only_get_the_ram_that_agents_leave() {
    let d = daemon("agents", 1_000);
    let agent = d.agent();
    d.pager().set_time_share_quantum_ms(0);
    // The agent goes to RAM for the first chat, with some 410 bytes, and the
    // chat, with 540, for the second one.
    d.chat("a", 0);
    d.chat("b", 0);
    assert_eq!(d.kept(), ["resident", "suspended"]);
    d.chat("c", 0);
    assert_eq!(d.kept(), ["resident", "suspended"], "the older chat went");
    assert_eq!(d.files(), 0, "and not the agent");

    // A second agent's image needs the room of the chat that is there.
    let second = d.agent();
    d.chat("d", 0);
    assert_eq!(d.kept(), ["resident"]);
    assert_eq!(d.files(), 0);
    for id in [agent, second] {
        d.pager().infer(&id, "still there?", 8, None).unwrap();
        let p = d.pager();
        let held = (0..60).find_map(|c| p.substrate().ctx_history(c)).unwrap();
        assert!(held.starts_with(&"a".repeat(400)));
    }
}

/// A chat in RAM is there for its next turn even if that has to come twice.
#[test]
fn a_refused_turn_leaves_the_chat_where_it_is() {
    let d = daemon("refused", u64::MAX);
    d.chat("a", 0);
    let agent = d.agent();
    assert_eq!(d.kept(), ["suspended"]);
    let (status, answer) = d.post("m", "a", 1);
    assert_eq!(status, 503, "{answer}");
    assert_eq!(d.kept(), ["suspended"]);
    d.pager().suspend(&agent).unwrap();
    assert!(d.chat("a", 1) >= 500);
}

/// The wait that a refusal promised goes on, also for a chat in RAM.
#[test]
fn a_chat_in_ram_waits_no_longer_than_it_was_told() {
    use std::sync::atomic::{AtomicU64, Ordering};
    let d = daemon("wait", u64::MAX);
    let clock = std::sync::Arc::new(AtomicU64::new(1));
    let now = std::sync::Arc::clone(&clock);
    d.pager()
        .set_clock(Box::new(move || now.load(Ordering::SeqCst)));
    d.pager().set_time_share_quantum_ms(30_000);
    d.chat("a", 0);
    d.agent();
    assert_eq!(d.post("m", "a", 1).0, 503);
    clock.store(30_001, Ordering::SeqCst);
    assert!(d.chat("a", 1) >= 500);
}

#[test]
fn an_image_that_does_not_load_costs_a_reading_and_no_more() {
    for why in ["state seq size mismatch on load", "the device is busy"] {
        let d = daemon("broken", u64::MAX);
        d.chat("a", 0);
        d.chat("b", 0);
        d.pager().substrate_mut().fail_next_load_state(why);
        assert_eq!(d.post("m", "a", 1).0, 200, "{why}");
        assert!(d.chat("a", 2) >= 500, "{why}");
        assert!(d.chat("b", 1) >= 500, "{why}");
    }
}

#[test]
fn a_chat_in_ram_outlives_its_model_on_the_card_and_ends_with_a_swap() {
    let d = daemon("model", u64::MAX);
    d.chat("a", 0);
    assert_eq!(d.post("other", "x", 0).0, 200);
    assert_eq!(d.kept(), ["resident", "suspended"]);
    d.pager().unload_model("m").unwrap();
    // Nobody can tell what it holds while the model is away.
    assert_eq!(d.post("m", "a", 1).0, 200);
    d.pager().release_gpu().unwrap();
    assert_eq!(d.kept(), [""; 0]);
    assert_eq!(d.post("m", "a", 2).0, 200);
}
