//! llama-server conversation slots kept across a swap (`bloomery_swap::slots`).
//!
//! Two halves: the swap sequence (slots saved after the chats drain and
//! before the stop, restored after the start, failures reported and never
//! fatal) against a fake host, and the HTTP calls themselves against a fake
//! llama-server on a loopback port.

use bloomery_swap::error::SwapError;
use bloomery_swap::host::Host;
use bloomery_swap::slots::{
    parse_slot_ids, restore_slots, save_slots, slot_filename, wait_healthy, SavedSlot,
};
use bloomery_swap::{run_swap, SwapPolicy};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

const MIB: u64 = 1024 * 1024;

struct FakeHost {
    events: Vec<String>,
    engine_up: bool,
    comfy_up: bool,
    used: u64,
    save: Result<Vec<SavedSlot>, String>,
    restore_fails: bool,
}

impl FakeHost {
    fn new(engine_up: bool, save: Result<Vec<SavedSlot>, String>) -> Self {
        Self {
            events: Vec::new(),
            engine_up,
            comfy_up: false,
            used: 200 * MIB,
            save,
            restore_fails: false,
        }
    }
}

impl Host for FakeHost {
    fn basalt_running(&mut self) -> Result<bool, SwapError> {
        Ok(self.engine_up)
    }
    fn stop_basalt(&mut self) -> Result<(), SwapError> {
        self.events.push("stop".into());
        self.engine_up = false;
        Ok(())
    }
    fn start_basalt(&mut self) -> Result<(), SwapError> {
        self.events.push("start".into());
        self.engine_up = true;
        Ok(())
    }
    fn comfy_running(&mut self) -> Result<bool, SwapError> {
        Ok(self.comfy_up)
    }
    fn start_comfy(&mut self) -> Result<(), SwapError> {
        self.comfy_up = true;
        Ok(())
    }
    fn stop_comfy(&mut self) -> Result<(), SwapError> {
        self.comfy_up = false;
        Ok(())
    }
    fn wait_comfy_ready(&mut self) -> Result<(), SwapError> {
        Ok(())
    }
    fn generate(&mut self, prompt: &str) -> Result<PathBuf, SwapError> {
        self.events.push("generate".into());
        Ok(PathBuf::from(format!("/tmp/{prompt}.png")))
    }
    fn used_vram_bytes(&mut self) -> Option<u64> {
        Some(self.used)
    }
    fn own_vram_bytes(&mut self) -> Option<u64> {
        Some(0)
    }
    fn sleep_ms(&mut self, _ms: u64) {}
    fn aborted(&self) -> bool {
        false
    }
    fn save_engine_slots(&mut self) -> Result<Vec<SavedSlot>, SwapError> {
        self.events.push("save_slots".into());
        self.save.clone().map_err(SwapError::Host)
    }
    fn restore_engine_slots(&mut self, saved: &[SavedSlot]) -> Result<usize, SwapError> {
        self.events.push(format!("restore_slots:{}", saved.len()));
        if self.restore_fails {
            return Err(SwapError::Host("no slot-save path".into()));
        }
        Ok(saved.len())
    }
}

fn policy() -> SwapPolicy {
    SwapPolicy {
        idle_limit_bytes: 1024 * MIB,
        vram_wait_ms: 1_000,
        poll_ms: 1,
        chat_wait_ms: 10,
    }
}

fn two_slots() -> Vec<SavedSlot> {
    (0..2)
        .map(|id| SavedSlot {
            id,
            filename: slot_filename(id),
            n_saved: 10,
        })
        .collect()
}

#[test]
fn slots_are_saved_before_the_stop_and_restored_after_the_start() {
    let mut host = FakeHost::new(true, Ok(two_slots()));
    let outcome = run_swap(&mut host, &["cat".into()], &policy()).unwrap();
    assert_eq!(
        host.events,
        ["save_slots", "stop", "generate", "start", "restore_slots:2"]
    );
    assert_eq!(outcome.restored_slots, 2);
    assert_eq!(outcome.slot_note, None);
}

#[test]
fn a_failed_save_is_reported_and_the_swap_still_runs() {
    let mut host = FakeHost::new(true, Err("GET /slots refused (501)".into()));
    let outcome = run_swap(&mut host, &["cat".into()], &policy()).unwrap();
    assert_eq!(host.events, ["save_slots", "stop", "generate", "start"]);
    assert_eq!(outcome.restored_slots, 0);
    assert!(outcome.slot_note.unwrap().contains("slot save failed"));
}

#[test]
fn a_failed_restore_is_reported_and_the_swap_still_succeeds() {
    let mut host = FakeHost::new(true, Ok(two_slots()));
    host.restore_fails = true;
    let outcome = run_swap(&mut host, &["cat".into()], &policy()).unwrap();
    assert!(outcome.restored_basalt);
    assert_eq!(outcome.restored_slots, 0);
    assert!(outcome.slot_note.unwrap().contains("slot restore failed"));
}

#[test]
fn nothing_is_saved_when_the_engine_was_not_running() {
    let mut host = FakeHost::new(false, Ok(two_slots()));
    let outcome = run_swap(&mut host, &["cat".into()], &policy()).unwrap();
    assert!(!host.events.iter().any(|e| e.contains("slots")));
    assert_eq!(outcome.restored_slots, 0);
}

#[test]
fn slot_ids_parse_from_a_slots_listing() {
    let body = r#"[{"id":0,"n_ctx":4096,"is_processing":false},{"id":3,"n_ctx":4096}]"#;
    assert_eq!(parse_slot_ids(body).unwrap(), vec![0, 3]);
    assert!(parse_slot_ids(r#"{"error":"x"}"#).is_err());
    assert!(parse_slot_ids(r#"[{"n_ctx":1}]"#).is_err());
}

/// A fake llama-server: `/slots` lists two slots, slot 0 holds 12 tokens and
/// slot 1 none, `/health` is 503 for the first `loading` calls, and every
/// request line is recorded.
fn fake_llama_server(loading: usize, refuse_actions: bool) -> (u16, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    std::thread::spawn(move || {
        let mut health_calls = 0;
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut buf = [0u8; 4096];
            let n = stream.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]).to_string();
            let line = req.lines().next().unwrap_or("").to_string();
            let body_in = req.split("\r\n\r\n").nth(1).unwrap_or("").to_string();
            log.lock().unwrap().push(format!("{line} {body_in}"));
            let (status, body) = if line.starts_with("GET /health") {
                health_calls += 1;
                if health_calls <= loading {
                    (503, r#"{"error":"Loading model"}"#.to_string())
                } else {
                    (200, r#"{"status":"ok"}"#.to_string())
                }
            } else if line.starts_with("GET /slots") {
                (200, r#"[{"id":0},{"id":1}]"#.to_string())
            } else if refuse_actions {
                (
                    501,
                    r#"{"error":"This server does not support slots action."}"#.to_string(),
                )
            } else if line.contains("/slots/0?action=save") {
                (
                    200,
                    r#"{"id_slot":0,"n_saved":12,"n_written":4096}"#.to_string(),
                )
            } else if line.contains("/slots/1?action=save") {
                (
                    200,
                    r#"{"id_slot":1,"n_saved":0,"n_written":0}"#.to_string(),
                )
            } else if line.contains("action=restore") {
                (
                    200,
                    r#"{"id_slot":0,"n_restored":12,"n_read":4096}"#.to_string(),
                )
            } else {
                (404, "{}".to_string())
            };
            let resp = format!(
                "HTTP/1.1 {status} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
        }
    });
    (port, seen)
}

#[test]
fn every_slot_with_tokens_is_saved_and_restored_over_http() {
    let (port, seen) = fake_llama_server(2, false);
    let t = Duration::from_secs(2);
    let saved = save_slots("127.0.0.1", port, t).unwrap();
    assert_eq!(
        saved,
        vec![SavedSlot {
            id: 0,
            filename: "bloomery-swap-slot-0.bin".into(),
            n_saved: 12,
        }],
        "slot 1 holds nothing, so there is nothing to restore"
    );
    wait_healthy(
        "127.0.0.1",
        port,
        Duration::from_secs(5),
        Duration::from_millis(10),
    )
    .unwrap();
    assert_eq!(restore_slots("127.0.0.1", port, &saved, t).unwrap(), 1);
    let seen = seen.lock().unwrap();
    assert!(seen
        .iter()
        .any(|l| l.contains("POST /slots/0?action=restore")
            && l.contains(r#""filename":"bloomery-swap-slot-0.bin""#)));
    assert_eq!(
        seen.iter().filter(|l| l.starts_with("GET /health")).count(),
        3,
        "two 503s while loading, then the 200"
    );
}

#[test]
fn a_server_without_a_slot_save_path_is_a_named_error() {
    let (port, _) = fake_llama_server(0, true);
    let err = save_slots("127.0.0.1", port, Duration::from_secs(2)).unwrap_err();
    assert!(err.to_string().contains("refused (501)"), "{err}");
}
