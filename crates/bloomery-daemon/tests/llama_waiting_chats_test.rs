//! A chat that waited for its next turn in RAM, or in a folder on disk, goes on
//! as if it had stayed on the card, on the real llama.cpp and a tiny model of noise (CPU, no
//! download). It takes the likeliest token each time, so an image that held
//! anything else would change its nonsense.
#![cfg(feature = "llama")]

mod common;
#[path = "../../bloomery-substrate/tests/common/tiny_model.rs"]
mod tiny_model;

use std::sync::{Arc, Mutex};

use bloomery_core::journal::{replay, Event, Journal, PagerOpKind};
use bloomery_daemon::agents::ImageStore;
use bloomery_daemon::pager::Pager;
use bloomery_substrate::llama::LlamaSubstrate;
use common::pager::{fresh_dir, meta};
use common::pager_weights::MIB;
use serde_json::{json, Value};
use tiny_model::{tiny_model, Kind};

const CHATS: [&str; 3] = [
    "What is the capital of France?",
    "Name a color, and say why.",
    "How many legs has a spider?",
];

/// The reply to `messages`, and how much of them was there already.
fn ask(addr: &str, model: &str, messages: &[Value]) -> (String, u64) {
    let body = json!({"model": model, "max_tokens": 40, "temperature": 0, "messages": messages});
    let path = "/v1/chat/completions";
    let (st, body) = common::http(addr, "POST", path, &body.to_string());
    assert_eq!(st, 200, "{model}: {body}");
    let body: Value = serde_json::from_str(&body).unwrap();
    let cached = &body["usage"]["prompt_tokens_details"]["cached_tokens"];
    let text = body["choices"][0]["message"]["content"].to_string();
    (text, cached.as_u64().unwrap())
}

/// The messages of chat `name` up to its turn `turn`.
fn messages(name: &str, turn: usize) -> Vec<Value> {
    let mut all = vec![json!({"role": "user", "content": name.repeat(4)})];
    for n in 1..=turn {
        all.push(json!({"role": "assistant", "content": "I do not know."}));
        all.push(json!({"role": "user", "content": format!("Question {n}?")}));
    }
    all
}

/// One test, because the backend starts once in a process.
#[test]
fn a_waiting_chat_goes_on_as_it_would_have_on_the_card() {
    let dir = fresh_dir("bloomery-llama-chats-in-ram");
    let journal = dir.join("j.jsonl");
    // A token is charged 56 KiB, so one context of 1,024 fits.
    let mut p = Pager::new(
        LlamaSubstrate::new().unwrap(),
        Journal::open(&journal).unwrap(),
        ImageStore::new(&dir.join("img")).unwrap(),
        Box::new(|| Some(66 * MIB)),
    );
    p.set_ctx_overhead_bytes(0);
    p.set_kept_chats(4);
    let charged = bloomery_core::gguf::GgufMeta {
        training_ctx: 1024,
        ..meta(MIB)
    };
    let models = [
        ("plain", tiny_model("in-ram-plain", Kind::Plain, 1)),
        ("hybrid", tiny_model("in-ram-hybrid", Kind::Hybrid, 2)),
    ];
    for (name, file) in &models {
        p.register_model(name, file, charged.clone(), None).unwrap();
    }
    let p = Arc::new(Mutex::new(p));
    let (port, handle) = bloomery_daemon::http::serve_shared(Arc::clone(&p), 0);
    let addr = format!("127.0.0.1:{port}");
    let loads = |tier: &str| {
        let of_tier = |e: &Event| {
            matches!(e, Event::PagerOp { op: PagerOpKind::ResumeLoad, image_tier, .. }
                if image_tier == tier)
        };
        let events = replay(&journal).unwrap().into_iter();
        events.filter(of_tier).count()
    };

    for (name, _) in &models {
        // Each turn by itself, read whole.
        let mut alone = Vec::new();
        for chat in CHATS {
            for turn in 0..3 {
                let (text, cached) = ask(&addr, name, &messages(chat, turn));
                assert_eq!(cached, 0);
                alone.push(text);
                let path = format!("/models/{name}/unload");
                let (st, body) = common::http(&addr, "POST", &path, "");
                assert_eq!(st, 204, "{body}");
            }
        }

        // And in turns with the others. A running state cannot go back from
        // an image, so such a model reads its chats again.
        let goes_back = *name == "plain";
        for tier in ["ram", "nvme"] {
            if tier == "nvme" {
                let chats = dir.join("chats");
                let _ = std::fs::create_dir(&chats);
                let mut p = p.lock().unwrap();
                p.release_gpu().unwrap();
                assert_eq!(p.set_chat_disk(&chats, u64::MAX, 0).unwrap(), None);
            }
            let before = loads(tier);
            for turn in 0..3 {
                for (i, chat) in CHATS.iter().enumerate() {
                    let (text, cached) = ask(&addr, name, &messages(chat, turn));
                    assert_eq!(text, alone[i * 3 + turn], "{name} {tier}: {chat} {turn}");
                    let reused = turn > 0 && goes_back;
                    assert_eq!(
                        cached > 100,
                        reused,
                        "{name} {tier}: {chat} {turn}: {cached}"
                    );
                }
            }
            assert_eq!(loads(tier) - before, if goes_back { 6 } else { 0 });
        }
    }
    handle.shutdown();
    for (_, file) in &models {
        std::fs::remove_file(file).unwrap();
    }
}
