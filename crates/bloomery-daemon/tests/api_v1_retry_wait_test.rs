//! `/v1`'s `Retry-After` has to be true for a client that obeys it.
//!
//! A call without an agent header runs on an agent made for that call and
//! removed after it. The equal-priority wait is kept per agent, so it used
//! to start again on every call: the Dec 25, 2026 GPU run was refused at 0,
//! 30.6 and 61.1 s, each time told to retry in 30 s.
//!
//! Same fixture arithmetic as `pager_retry_after_test.rs`: weights 200 MiB,
//! budget 270 MiB, and an agent of 1,024 tokens leaves room for 256. A chat
//! that fits there does not wait (`api_v1_beside_agents_test.rs`), so this
//! one asks for more.

mod common;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use bloomery_daemon::pager::Pager;
use bloomery_daemon::test_support::dispatch_v1_fake;
use bloomery_substrate::fake::FakeSubstrate;
use common::pager::{fresh_dir, meta, pager_in, write_gguf};

const MIB: u64 = 1024 * 1024;
const QUANTUM_MS: u64 = 30_000;

/// A pager whose room is taken by one idle agent at the `/v1` default
/// priority.
fn contended(tag: &str) -> (Mutex<Pager<FakeSubstrate>>, Arc<AtomicU64>, String) {
    let dir = fresh_dir(tag);
    let clock = Arc::new(AtomicU64::new(0));
    let (mut p, _, _) = pager_in(&dir, 8, Some(270 * MIB));
    let t = Arc::clone(&clock);
    p.set_clock(Box::new(move || t.load(Ordering::SeqCst)));
    p.set_time_share_quantum_ms(QUANTUM_MS);
    let gguf = write_gguf(&dir, "qwen.gguf", b"weights");
    p.register_model("qwen", &gguf, meta(200 * MIB), None)
        .unwrap();
    let priority = p.default_priority();
    let resident = p
        .create_agent("qwen", priority, Some(1024), 10_000)
        .unwrap();
    p.infer(&resident.id, "hello", 16, None).unwrap();
    (Mutex::new(p), clock, resident.id)
}

fn chat(pager: &Mutex<Pager<FakeSubstrate>>) -> (u16, String) {
    let body = r#"{"model":"qwen","messages":[{"role":"user","content":"hi"}],"max_tokens":400}"#;
    dispatch_v1_fake(pager, "POST", "/v1/chat/completions", body, None)
}

fn assert_refused_for(pager: &Mutex<Pager<FakeSubstrate>>, ms: u64) {
    let (status, body) = chat(pager);
    assert_eq!(status, 503, "{body}");
    assert!(
        body.contains(&format!("a retry can place it in {ms} ms")),
        "wanted a {ms} ms hint: {body}"
    );
}

#[test]
fn a_client_that_waits_out_the_hint_is_placed() {
    let (pager, clock, _) = contended("bloomery-v1-wait-obeyed");
    assert_refused_for(&pager, 30_000);
    clock.store(30_600, Ordering::SeqCst);
    let (status, body) = chat(&pager);
    assert_eq!(status, 200, "the hint said 30 s: {body}");
}

#[test]
fn an_early_retry_is_told_the_time_still_left() {
    let (pager, clock, _) = contended("bloomery-v1-wait-early");
    assert_refused_for(&pager, 30_000);
    clock.store(12_000, Ordering::SeqCst);
    assert_refused_for(&pager, 18_000);
}

#[test]
fn a_placed_call_ends_the_wait() {
    let (pager, clock, resident) = contended("bloomery-v1-wait-cleared");
    assert_refused_for(&pager, 30_000);
    clock.store(30_000, Ordering::SeqCst);
    assert_eq!(chat(&pager).0, 200);
    // The evicted agent comes back, and the next anonymous call starts over.
    pager
        .lock()
        .unwrap()
        .infer(&resident, "back", 16, None)
        .unwrap();
    clock.store(31_000, Ordering::SeqCst);
    assert_refused_for(&pager, 30_000);
}

#[test]
fn a_wait_nobody_came_back_for_expires() {
    let (pager, clock, _) = contended("bloomery-v1-wait-expired");
    assert_refused_for(&pager, 30_000);
    clock.store(2 * QUANTUM_MS + 1, Ordering::SeqCst);
    assert_refused_for(&pager, 30_000);
}
