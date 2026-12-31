//! That unloading an idle model changes no answer, on the real llama.cpp and
//! two tiny models of noise (CPU, no download). They take the likeliest token
//! each time, so the same question gets the same nonsense, and anything left
//! over from another chat or model would show.
#![cfg(feature = "llama")]

mod common;
#[path = "../../bloomery-substrate/tests/common/tiny_model.rs"]
mod tiny_model;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use bloomery_core::journal::{replay, Event, Journal};
use bloomery_daemon::agents::ImageStore;
use bloomery_daemon::pager::Pager;
use bloomery_substrate::llama::LlamaSubstrate;
use common::pager::{fresh_dir, meta};
use common::pager_weights::MIB;
use serde_json::{json, Value};
use tiny_model::{tiny_model, Kind};

const QUESTIONS: [&str; 3] = [
    "What is the capital of France? Answer in one word.",
    "What is the capital of Italy? Answer in one word.",
    "Name a color.",
];

/// The daemon as `/v1` sees it, over llama.cpp.
struct Daemon {
    addr: String,
    journal: PathBuf,
}

impl Daemon {
    fn ask(&self, model: &str, question: &str) -> String {
        let body = json!({"model": model, "max_tokens": 60, "temperature": 0,
            "messages": [{"role": "user", "content": question}]});
        let path = "/v1/chat/completions";
        let (st, body) = common::http(&self.addr, "POST", path, &body.to_string());
        assert_eq!(st, 200, "{model}: {body}");
        let body: Value = serde_json::from_str(&body).unwrap();
        body["choices"][0]["message"]["content"].to_string()
    }

    fn unload(&self, model: &str) {
        let path = format!("/models/{model}/unload");
        let (st, body) = common::http(&self.addr, "POST", &path, "");
        assert_eq!(st, 204, "{body}");
    }

    fn unloaded(&self) -> usize {
        let events = replay(&self.journal).unwrap().into_iter();
        let mine = |e: &Event| matches!(e, Event::SchedulerDecision { decision, .. } if decision.starts_with("unload_idle"));
        events.filter(mine).count()
    }
}

/// One test, because the backend starts once in a process.
#[test]
fn an_answer_is_the_same_whether_a_model_was_unloaded_before_it_or_not() {
    let dir = fresh_dir("bloomery-llama-idle-models");
    let journal = dir.join("j.jsonl");
    let images = ImageStore::new(&dir.join("img")).unwrap();
    // Each model is charged 200 MiB, and beside the other one there is room
    // for 91 tokens: less than a question and its answer may need.
    let mut p = Pager::new(
        LlamaSubstrate::new().unwrap(),
        Journal::open(&journal).unwrap(),
        images,
        Box::new(|| Some(405 * MIB)),
    );
    p.set_unload_idle_models(true);
    p.set_ctx_overhead_bytes(0);
    p.set_kept_chats(4);
    let charged = bloomery_core::gguf::GgufMeta {
        training_ctx: 1024,
        ..meta(200 * MIB)
    };
    let files = [
        ("hybrid", tiny_model("hybrid", Kind::Hybrid, 1)),
        ("plain", tiny_model("plain", Kind::Plain, 2)),
    ];
    for (name, file) in &files {
        p.register_model(name, file, charged.clone(), None).unwrap();
    }
    let (port, handle) = bloomery_daemon::http::serve_shared(Arc::new(Mutex::new(p)), 0);
    let daemon = Daemon {
        addr: format!("127.0.0.1:{port}"),
        journal,
    };

    // By itself: the model was just loaded, and no other one is.
    let mut alone = Vec::new();
    for (name, _) in &files {
        for question in QUESTIONS {
            alone.push((name, question, daemon.ask(name, question)));
            daemon.unload(name);
        }
    }
    assert_eq!(daemon.unloaded(), 0);
    let mut different: Vec<_> = alone.iter().map(|(_, _, answer)| answer).collect();
    different.sort();
    different.dedup();
    assert_eq!(different.len(), alone.len(), "{alone:?}");

    // In every order, each one after the other model had to go.
    for shift in 0..3 {
        for i in 0..3 {
            for (name, question, answer) in [&alone[i], &alone[3 + (i + shift) % 3]] {
                assert_eq!(&daemon.ask(name, question), answer, "{name}: {question}");
            }
        }
    }
    let unloaded = daemon.unloaded();
    assert!(unloaded >= 10, "only {unloaded} unloads in between");
    // And again right away, with a finished chat still there.
    for (name, question, answer) in &alone {
        assert_eq!(&daemon.ask(name, question), answer, "{name}: {question}");
    }
    handle.shutdown();
    for (_, file) in &files {
        std::fs::remove_file(file).unwrap();
    }
}
