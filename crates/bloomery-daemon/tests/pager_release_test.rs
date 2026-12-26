//! `POST /gpu/release` and `Pager::release_gpu`: everything the daemon holds
//! on the GPU is let go before a swap, and one agent that cannot be saved
//! does not cost the others their memory. GPU-free.

mod common;

use std::sync::{Arc, Mutex};

use bloomery_daemon::pager::*;
use bloomery_substrate::fake::FakeSubstrate;
use common::pager::{fresh_dir, meta, pager_in, write_gguf};

fn pager_with(name: &str, agents: usize) -> (Pager<FakeSubstrate>, Vec<String>) {
    let dir = fresh_dir(name);
    let (mut p, _, _) = pager_in(&dir, 16, Some(1 << 32));
    let gguf = write_gguf(&dir, "fake.gguf", b"w");
    p.register_model("qwen", &gguf, meta(1000), None).unwrap();
    let ids = (0..agents)
        .map(|_| p.create_agent("qwen", 100, Some(1_000), 10_000).unwrap().id)
        .collect();
    (p, ids)
}

fn states(p: &Pager<FakeSubstrate>) -> Vec<&'static str> {
    let mut agents = p.status().agents;
    agents.sort_by(|a, b| a.id.cmp(&b.id));
    agents.iter().map(|a| a.state).collect()
}

#[test]
fn every_agent_is_saved_the_model_unloaded_and_all_of_it_comes_back() {
    let (mut p, ids) = pager_with("bloomery-release-all", 3);
    p.infer(&ids[0], "one ", 16, None).unwrap();
    p.infer(&ids[1], "two ", 16, None).unwrap();
    // Resident but never spoken to: released, with nothing to report.
    p.resume(&ids[2]).unwrap();

    let done = p.release_gpu().unwrap();
    assert_eq!(done.saved, ids[..2]);
    assert!(done.failed.is_empty(), "{done:?}");
    assert_eq!(done.unloaded, ["qwen"]);
    assert_eq!(p.status().resident_kv_bytes, 0);
    assert_eq!(states(&p), ["suspended"; 3]);

    p.infer(&ids[0], "more", 16, None).unwrap();
    let kept = (1..12).any(|c| {
        p.substrate()
            .ctx_history(c)
            .is_some_and(|h| h.starts_with("one ") && h.ends_with("more"))
    });
    assert!(kept, "the agent did not get its memory back");
}

#[test]
fn an_agent_that_cannot_be_saved_does_not_hold_up_the_others() {
    let (mut p, ids) = pager_with("bloomery-release-one-fails", 2);
    for id in &ids {
        p.infer(id, "hi", 16, None).unwrap();
    }
    p.substrate_mut().run_weights_elsewhere();
    p.substrate_mut().fail_next_save_state("no room to copy");
    let done = p.release_gpu().unwrap();
    assert_eq!(done.saved, ids[1..]);
    assert_eq!(done.failed.len(), 1);
    assert_eq!(done.failed[0].name, ids[0]);
    assert!(done.failed[0].reason.contains("no room to copy"));
    // Still live, so it is only lost if the swap really stops the engine.
    assert_eq!(states(&p), ["resident", "suspended"]);
    assert!(
        done.unloaded.is_empty(),
        "Basalt is not the daemon's to stop"
    );
}

#[test]
fn an_agent_whose_engine_already_died_is_not_called_saved() {
    let (mut p, ids) = pager_with("bloomery-release-dead", 1);
    p.infer(&ids[0], "hi", 16, None).unwrap();
    p.substrate_mut().lose_contexts();
    let done = p.release_gpu().unwrap();
    assert!(done.saved.is_empty());
    assert_eq!(done.failed[0].name, ids[0]);
    // The release is not the agent's request, so the agent still hears of it.
    assert!(matches!(
        p.infer(&ids[0], "hello", 16, None),
        Err(PagerError::AgentMemoryLost(_))
    ));
}

#[test]
fn a_running_reply_answers_busy_instead_of_queueing_the_release() {
    let (p, _) = pager_with("bloomery-release-busy", 0);
    let pager = Arc::new(Mutex::new(p));
    let (port, handle) = bloomery_daemon::http::serve_shared(Arc::clone(&pager), 0);
    let addr = format!("127.0.0.1:{port}");
    let running = pager.lock().unwrap();
    let (st, body) = common::http(&addr, "POST", "/gpu/release", r#"{"wait_ms":50}"#);
    assert_eq!(st, 503, "{body}");
    assert!(body.contains("pager_busy"), "{body}");
    drop(running);
    let (st, body) = common::http(&addr, "POST", "/gpu/release", "");
    assert_eq!(st, 200, "{body}");
    handle.shutdown();
}
