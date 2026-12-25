//! `GET /status` answers while the pager's lock is held, as it is for the
//! whole of a generation, instead of queueing behind it.
//!
//! kvpress (Dec 25, 2026) saw 40 `/status` answers in 19 minutes of load,
//! with one gap of 7 minutes: the handler waited on the pager's lock, and
//! every worker could be parked on that lock with none left to take the
//! request.

mod common;

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use common::http;

fn serve() -> (
    String,
    bloomery_daemon::http::ServerHandle,
    Arc<Mutex<bloomery_daemon::pager::Pager<bloomery_substrate::fake::FakeSubstrate>>>,
    std::path::PathBuf,
) {
    let (dir, pager) = bloomery_daemon::test_support::fake_pager_for_v1();
    let pager = Arc::new(pager);
    let (port, handle) = bloomery_daemon::http::serve_shared(Arc::clone(&pager), 0);
    (format!("127.0.0.1:{port}"), handle, pager, dir)
}

#[test]
fn status_is_fresh_when_the_pager_is_free() {
    let (addr, handle, _pager, dir) = serve();
    let (st, body) = http(&addr, "GET", "/status", "");
    assert_eq!(st, 200, "{body}");
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["stale"], false);
    assert!(v.get("snapshot_age_ms").is_none());
    handle.shutdown();
    let _ = std::fs::remove_dir_all(dir);
}

/// The lock held here stands in for a long generation; the requests parked
/// on it stand in for the clients waiting their turn.
#[test]
fn status_answers_from_the_last_snapshot_while_the_pager_is_busy() {
    let (addr, handle, pager, dir) = serve();
    // A fresh read first, so the board holds the agent this test makes.
    let created = {
        let mut p = pager.lock().unwrap();
        let a = p.create_agent("qwen", 50, None, 1_000_000).unwrap();
        p.publish_status(Some(format!("infer {}", a.id)));
        a.id
    };

    let guard = pager.lock().unwrap();
    // More pager-bound requests than there are workers: before the fix each
    // one parked a worker on the lock, and `/status` had nobody to take it.
    let parked: Vec<_> = (0..6)
        .map(|_| {
            let addr = addr.clone();
            std::thread::spawn(move || {
                http(
                    &addr,
                    "POST",
                    "/agents",
                    r#"{"model":"qwen","priority":50,"budget_tokens":1000}"#,
                )
            })
        })
        .collect();
    std::thread::sleep(Duration::from_millis(200));

    let started = Instant::now();
    let (st, body) = http(&addr, "GET", "/status", "");
    let took = started.elapsed();
    assert_eq!(st, 200, "{body}");
    assert!(took < Duration::from_secs(2), "/status took {took:?}");
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["stale"], true, "{body}");
    assert!(v["snapshot_age_ms"].as_u64().is_some(), "{body}");
    assert_eq!(v["busy_with"], format!("infer {created}"));
    assert!(
        v["agents"]
            .as_array()
            .unwrap()
            .iter()
            .any(|a| a["id"] == created.as_str()),
        "the snapshot holds what the pager published: {body}"
    );

    drop(guard);
    for t in parked {
        let (st, body) = t.join().unwrap();
        assert_eq!(st, 201, "{body}");
    }
    let (st, body) = http(&addr, "GET", "/status", "");
    assert_eq!(st, 200, "{body}");
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["stale"], false);
    handle.shutdown();
    let _ = std::fs::remove_dir_all(dir);
}
