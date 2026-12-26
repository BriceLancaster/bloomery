//! Agents are saved after the swap lock is taken and before Basalt stops,
//! and a daemon that cannot save them never blocks the image.

use bloomery_swap::daemon::{release, DaemonAddress, DaemonRelease};
use bloomery_swap::error::SwapError;
use bloomery_swap::host::Host;
use bloomery_swap::{run_swap, SwapPolicy};
use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;

const MIB: u64 = 1024 * 1024;

type Answer = Result<DaemonRelease, SwapError>;

struct FakeHost {
    events: Vec<&'static str>,
    basalt_up: bool,
    /// What the daemon answers, in order; the last one repeats.
    answers: VecDeque<fn() -> Answer>,
    abort_after_release: bool,
}

impl FakeHost {
    fn new(basalt_up: bool, answers: &[fn() -> Answer]) -> Self {
        Self {
            events: Vec::new(),
            basalt_up,
            answers: answers.iter().copied().collect(),
            abort_after_release: false,
        }
    }

    fn count(&self, event: &str) -> usize {
        self.events.iter().filter(|e| **e == event).count()
    }
}

impl Host for FakeHost {
    fn basalt_running(&mut self) -> Result<bool, SwapError> {
        Ok(self.basalt_up)
    }
    fn stop_basalt(&mut self) -> Result<(), SwapError> {
        self.events.push("stop_basalt");
        self.basalt_up = false;
        Ok(())
    }
    fn start_basalt(&mut self) -> Result<(), SwapError> {
        self.basalt_up = true;
        Ok(())
    }
    fn comfy_running(&mut self) -> Result<bool, SwapError> {
        Ok(false)
    }
    fn start_comfy(&mut self) -> Result<(), SwapError> {
        self.events.push("start_comfy");
        Ok(())
    }
    fn stop_comfy(&mut self) -> Result<(), SwapError> {
        Ok(())
    }
    fn wait_comfy_ready(&mut self) -> Result<(), SwapError> {
        Ok(())
    }
    fn generate(&mut self, _prompt: &str) -> Result<PathBuf, SwapError> {
        Ok(PathBuf::from("/tmp/out.png"))
    }
    fn used_vram_bytes(&mut self) -> Option<u64> {
        Some(if self.basalt_up {
            12_000 * MIB
        } else {
            200 * MIB
        })
    }
    fn own_vram_bytes(&mut self) -> Option<u64> {
        Some(0)
    }
    fn sleep_ms(&mut self, ms: u64) {
        std::thread::sleep(std::time::Duration::from_millis(ms));
    }
    fn aborted(&self) -> bool {
        self.abort_after_release && self.count("release") > 0
    }
    fn chats_in_flight(&mut self) -> bool {
        self.events.push("drain");
        false
    }
    fn release_daemon(&mut self) -> Answer {
        self.events.push("release");
        let answer = self.answers[0];
        if self.answers.len() > 1 {
            self.answers.pop_front();
        }
        answer()
    }
}

fn policy(chat_wait_ms: u64) -> SwapPolicy {
    SwapPolicy {
        idle_limit_bytes: 1024 * MIB,
        vram_wait_ms: 1_000,
        poll_ms: 1,
        chat_wait_ms,
    }
}

fn busy() -> Answer {
    Ok(DaemonRelease::Busy(Some("infer a1".into())))
}

fn saved_two() -> Answer {
    Ok(DaemonRelease::Done {
        saved: 2,
        note: None,
    })
}

#[test]
fn agents_are_saved_before_the_drain_and_the_stop() {
    let mut host = FakeHost::new(true, &[busy, busy, saved_two]);
    let outcome = run_swap(&mut host, &["x".into()], &policy(5_000)).unwrap();
    assert_eq!(
        host.events,
        [
            "release",
            "release",
            "release",
            "drain",
            "stop_basalt",
            "start_comfy"
        ]
    );
    assert_eq!(outcome.saved_agents, 2);
    assert_eq!(outcome.agent_note, None);
}

#[test]
fn a_reply_that_never_ends_is_given_up_on_and_said() {
    let mut host = FakeHost::new(true, &[busy]);
    let outcome = run_swap(&mut host, &["x".into()], &policy(30)).unwrap();
    assert!(host.count("release") > 1);
    assert_eq!(outcome.saved_agents, 0);
    let note = outcome.agent_note.unwrap();
    assert!(
        note.contains("not saved") && note.contains("infer a1"),
        "{note}"
    );
}

#[test]
fn a_daemon_that_is_down_does_not_block_the_image() {
    let down = || Err(SwapError::Host("connect 127.0.0.1:8181: refused".into()));
    let mut host = FakeHost::new(true, &[down]);
    let outcome = run_swap(&mut host, &["x".into()], &policy(5_000)).unwrap();
    assert_eq!(host.count("release"), 1, "an error is not worth waiting on");
    assert_eq!(outcome.images.len(), 1);
    assert!(outcome.agent_note.unwrap().contains("refused"));
}

/// The daemon may hold a llama.cpp model of its own while no engine runs.
#[test]
fn the_daemon_is_asked_even_when_no_engine_is_running() {
    let mut host = FakeHost::new(false, &[saved_two]);
    let outcome = run_swap(&mut host, &["x".into()], &policy(5_000)).unwrap();
    assert_eq!(host.events, ["release", "start_comfy"]);
    assert_eq!(outcome.saved_agents, 2);
}

#[test]
fn a_cancelled_swap_stops_asking() {
    let mut host = FakeHost::new(true, &[busy]);
    host.abort_after_release = true;
    let result = run_swap(&mut host, &["x".into()], &policy(60_000));
    assert!(matches!(result, Err(SwapError::Interrupted)));
    assert_eq!(host.events, ["release"], "Basalt was never touched");
}

/// Answers one request with `status` and `body`; returns what was asked.
fn one_answer(status: u16, body: &'static str) -> (DaemonAddress, std::thread::JoinHandle<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut raw = Vec::new();
        let mut buf = [0u8; 4096];
        while !raw.ends_with(b"}") {
            let n = stream.read(&mut buf).unwrap();
            raw.extend_from_slice(&buf[..n]);
        }
        write!(
            stream,
            "HTTP/1.1 {status} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        String::from_utf8(raw).unwrap()
    });
    let token = Some("s3cret".to_string());
    let address = DaemonAddress::parse(&format!("http://127.0.0.1:{port}/"), token).unwrap();
    (address, server)
}

#[test]
fn the_call_carries_the_token_and_reads_every_answer() {
    let (daemon, server) = one_answer(
        200,
        r#"{"saved":["a1","a2"],"failed":[{"name":"a3","reason":"no room"}],"unloaded":[],"unload_failed":[]}"#,
    );
    let DaemonRelease::Done { saved, note } = release(&daemon).unwrap() else {
        panic!("not done");
    };
    assert_eq!(saved, 2);
    assert_eq!(note.unwrap(), "agent a3 was not saved: no room");
    let asked = server.join().unwrap();
    assert!(asked.starts_with("POST /gpu/release HTTP/1.1"), "{asked}");
    assert!(
        asked.contains("Authorization: Bearer s3cret\r\n"),
        "{asked}"
    );
    assert!(!format!("{daemon:?}").contains("s3cret"));

    let (daemon, server) = one_answer(503, r#"{"error":"pager_busy","busy_with":"infer a1"}"#);
    assert_eq!(
        release(&daemon).unwrap(),
        DaemonRelease::Busy(Some("infer a1".into()))
    );
    server.join().unwrap();

    let (daemon, server) = one_answer(404, r#"{"error":"not_found"}"#);
    let err = release(&daemon).unwrap_err().to_string();
    assert!(err.contains("too old"), "{err}");
    server.join().unwrap();
}

#[test]
fn an_address_that_is_not_one_is_a_config_error() {
    for bad in ["", "8181", "localhost", "127.0.0.1:port", "http://x/y:1"] {
        assert!(DaemonAddress::parse(bad, None).is_err(), "{bad}");
    }
    let ok = DaemonAddress::parse("localhost:8181", None).unwrap();
    assert_eq!((ok.host.as_str(), ok.port), ("localhost", 8181));
}
