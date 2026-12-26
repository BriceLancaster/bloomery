//! A residency refusal says when a retry can place it, if the pager's own
//! rules will free room by themselves.
//!
//! kvpress (Dec 25, 2026): every native 409 cleared on retry within 6 to
//! 35 s, the time-share quantum at work, but the body said nothing was
//! reclaimable, so a client could not tell that waiting would help.
//!
//! Same fixture arithmetic as `pager_timeshare_test.rs`: weights 200 MiB,
//! budget 270 MiB, two 56 MiB contexts do not fit together.

mod common;

use std::io::{Read, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use bloomery_daemon::pager::*;
use bloomery_substrate::contract::VerifiedReply;
use common::pager::{fresh_dir, meta, pager_in, write_gguf};

const MIB: u64 = 1024 * 1024;
const WINDOW_CAP: u32 = 1024;
const WEIGHTS: u64 = 200 * MIB;

fn clocked_pager(
    tag: &str,
) -> (
    Pager<bloomery_substrate::fake::FakeSubstrate>,
    Arc<AtomicU64>,
    std::path::PathBuf,
) {
    let dir = fresh_dir(tag);
    let clock = Arc::new(AtomicU64::new(0));
    let (mut p, _, _) = pager_in(&dir, 4, Some(270 * MIB));
    let t = Arc::clone(&clock);
    p.set_clock(Box::new(move || t.load(Ordering::SeqCst)));
    p.set_time_share_quantum_ms(30_000);
    let gguf = write_gguf(&dir, "qwen.gguf", b"weights");
    p.register_model("qwen", &gguf, meta(WEIGHTS), None)
        .unwrap();
    (p, clock, dir)
}

fn retry_after(r: Result<VerifiedReply, PagerError>) -> Option<u64> {
    match r {
        Err(PagerError::Refused { retry_after_ms, .. }) => retry_after_ms,
        other => panic!("expected Refused, got {other:?}"),
    }
}

#[test]
fn an_equal_priority_refusal_names_the_quantum_still_to_run() {
    let (mut p, clock, _dir) = clocked_pager("bloomery-retry-after-timeshare");
    let a1 = p
        .create_agent("qwen", 100, Some(WINDOW_CAP), 10_000)
        .unwrap();
    let a2 = p
        .create_agent("qwen", 100, Some(WINDOW_CAP), 10_000)
        .unwrap();
    p.infer(&a1.id, "hello from a1", 16, None).unwrap();

    assert_eq!(
        retry_after(p.infer(&a2.id, "hello", 16, None)),
        Some(30_000)
    );
    clock.store(12_000, Ordering::SeqCst);
    assert_eq!(
        retry_after(p.infer(&a2.id, "hello", 16, None)),
        Some(18_000)
    );
    clock.store(30_000, Ordering::SeqCst);
    p.infer(&a2.id, "hello", 16, None)
        .expect("the hint was right: the time-share places it now");
}

#[test]
fn a_refusal_nothing_will_clear_by_itself_has_no_hint() {
    let (mut p, clock, _dir) = clocked_pager("bloomery-retry-after-none");
    let high = p
        .create_agent("qwen", 200, Some(WINDOW_CAP), 10_000)
        .unwrap();
    let low = p
        .create_agent("qwen", 100, Some(WINDOW_CAP), 10_000)
        .unwrap();
    p.infer(&high.id, "hello", 16, None).unwrap();

    // A higher-priority resident is never time-shared away, and with timed
    // priority off its priority never lapses: waiting cannot help.
    assert_eq!(retry_after(p.infer(&low.id, "hello", 16, None)), None);
    clock.store(120_000, Ordering::SeqCst);
    assert_eq!(retry_after(p.infer(&low.id, "hello", 16, None)), None);
}

#[test]
fn a_hold_that_will_lapse_names_the_time_it_has_left() {
    let (mut p, clock, _dir) = clocked_pager("bloomery-retry-after-hold");
    p.set_priority_hold(Some(60_000), 0);
    let held = p
        .create_agent("qwen", 200, Some(WINDOW_CAP), 10_000)
        .unwrap();
    let low = p
        .create_agent("qwen", 100, Some(WINDOW_CAP), 10_000)
        .unwrap();
    clock.store(5_000, Ordering::SeqCst);
    p.infer(&held.id, "hello", 16, None).unwrap(); // last use 5 s

    clock.store(20_000, Ordering::SeqCst);
    assert_eq!(
        retry_after(p.infer(&low.id, "hello", 16, None)),
        Some(45_000)
    );
    clock.store(65_000, Ordering::SeqCst);
    p.infer(&low.id, "hello", 16, None)
        .expect("the hold lapsed to 0, so the planner evicts the held agent");
}

/// The native 409 carries the hint as a field and as `Retry-After`.
#[test]
fn the_native_409_carries_retry_after_ms_and_the_header() {
    let (mut p, _clock, _dir) = clocked_pager("bloomery-retry-after-http");
    let a1 = p
        .create_agent("qwen", 100, Some(WINDOW_CAP), 10_000)
        .unwrap();
    let a2 = p
        .create_agent("qwen", 100, Some(WINDOW_CAP), 10_000)
        .unwrap();
    p.infer(&a1.id, "hello from a1", 16, None).unwrap();
    let (port, handle) = bloomery_daemon::http::serve(p, 0);

    let body = r#"{"prompt":"hello","max_tokens":16}"#;
    let mut s = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    write!(
        s,
        "POST /agents/{}/infer HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        a2.id,
        body.len()
    )
    .unwrap();
    let mut raw = String::new();
    s.read_to_string(&mut raw).unwrap();
    let (head, body) = raw.split_once("\r\n\r\n").unwrap();
    assert!(head.starts_with("HTTP/1.1 409"), "{head}");
    assert!(
        head.lines()
            .any(|l| l.eq_ignore_ascii_case("retry-after: 30")),
        "{head}"
    );
    let v: serde_json::Value = serde_json::from_str(body).unwrap();
    assert_eq!(v["retry_after_ms"], 30_000, "{body}");
    handle.shutdown();
}
