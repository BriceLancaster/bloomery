//! The GPU-swap gate without a Basalt origin, which is how the llama.cpp
//! daemon runs it: requests that touch the GPU wait for the swap lock.

mod common;

use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::Duration;

use bloomery_core::journal::Journal;
use bloomery_daemon::agents::ImageStore;
use bloomery_daemon::http::{serve_shared_with_swap_gate, ServerHandle};
use bloomery_daemon::pager::Pager;
use bloomery_daemon::swap_gate::SwapGateConfig;
use bloomery_substrate::fake::FakeSubstrate;
use bloomery_substrate::{CtxHandle, ModelHandle, Reply, Substrate, SubstrateError};
use common::pager::{fresh_dir, meta, ok, pager_in, write_gguf};

const CHAT: &str = r#"{"model":"qwen","messages":[{"role":"user","content":"hi"}]}"#;

fn serve(tag: &str, hold_secs: u64) -> (u16, ServerHandle, PathBuf) {
    let dir = fresh_dir(tag);
    let (mut p, _, _) = pager_in(&dir, 4, Some(1 << 30));
    let gguf = write_gguf(&dir, "qwen.gguf", b"weights");
    p.register_model("qwen", &gguf, meta(1000), None).unwrap();
    let lock_path = dir.join("swap.lock");
    let gate = SwapGateConfig {
        lock_path: lock_path.clone(),
        hold_secs,
        health_origin: None,
    };
    let (port, handle) = serve_shared_with_swap_gate(Arc::new(Mutex::new(p)), 0, gate);
    (port, handle, lock_path)
}

fn hold_lock(path: &Path) -> File {
    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(path)
        .unwrap();
    let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    assert_eq!(rc, 0);
    file
}

fn http(port: u16, method: &str, path: &str, body: &str) -> (u16, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(8)))
        .unwrap();
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut raw = String::new();
    stream.read_to_string(&mut raw).unwrap();
    let status = raw.split_whitespace().nth(1).unwrap().parse().unwrap();
    let body = raw.split_once("\r\n\r\n").map_or("", |(_, b)| b);
    (status, body.to_string())
}

#[test]
fn inference_waits_for_the_swap_while_status_answers() {
    let (port, handle, lock_path) = serve("bloomery-llama-gate-wait", 5);
    let lock = hold_lock(&lock_path);
    // More waiting requests than HTTP workers: none may hold one.
    let waiting: Vec<_> = (0..6)
        .map(|_| thread::spawn(move || http(port, "POST", "/v1/chat/completions", CHAT)))
        .collect();
    thread::sleep(Duration::from_millis(300));
    assert!(waiting.iter().all(|w| !w.is_finished()));
    assert_eq!(http(port, "GET", "/status", "").0, 200);
    drop(lock);
    let statuses: Vec<u16> = waiting.into_iter().map(|w| w.join().unwrap().0).collect();
    // The fixture has four replies scripted, so four of the six succeed.
    assert_eq!(statuses.iter().filter(|s| **s == 200).count(), 4);
    handle.shutdown();
}

/// There is no Basalt here, so an expired wait must not blame it.
#[test]
fn an_expired_wait_names_the_swap_not_basalt() {
    let (port, handle, lock_path) = serve("bloomery-llama-gate-expired", 0);
    let _lock = hold_lock(&lock_path);
    let (status, body) = http(port, "POST", "/v1/chat/completions", CHAT);
    assert_eq!(status, 502, "{body}");
    assert!(body.contains("gpu_swap_timeout"), "{body}");
    assert!(!body.contains("asalt"), "{body}");
    handle.shutdown();
}

/// A substrate whose first inference says that it has begun, then waits to be
/// let go: enough to hold the pager while a swap starts.
struct Slow {
    inner: FakeSubstrate,
    begun: mpsc::Sender<()>,
    go: mpsc::Receiver<()>,
}

impl Substrate for Slow {
    fn load_model(&mut self, path: &Path, n: u32) -> Result<ModelHandle, SubstrateError> {
        self.inner.load_model(path, n)
    }
    fn unload_model(&mut self, m: ModelHandle) -> Result<(), SubstrateError> {
        self.inner.unload_model(m)
    }
    fn create_context(&mut self, m: ModelHandle, n: u32) -> Result<CtxHandle, SubstrateError> {
        self.inner.create_context(m, n)
    }
    fn destroy_context(&mut self, c: CtxHandle) -> Result<(), SubstrateError> {
        self.inner.destroy_context(c)
    }
    fn infer(
        &mut self,
        c: CtxHandle,
        prompt: &str,
        max_tokens: u32,
        stop: Option<&str>,
    ) -> Result<Reply, SubstrateError> {
        let _ = self.begun.send(());
        let _ = self.go.recv_timeout(Duration::from_secs(5));
        self.inner.infer(c, prompt, max_tokens, stop)
    }
    fn save_state(&mut self, c: CtxHandle) -> Result<Vec<u8>, SubstrateError> {
        self.inner.save_state(c)
    }
    fn load_state(&mut self, c: CtxHandle, bytes: &[u8]) -> Result<(), SubstrateError> {
        self.inner.load_state(c, bytes)
    }
}

/// A request can pass the gate, queue behind a long reply, and get its turn
/// after a swap has begun. It must wait then too, on both APIs, and without
/// keeping the pager's lock.
#[test]
fn a_queued_request_does_not_run_inside_a_swap_that_started_meanwhile() {
    let dir = fresh_dir("bloomery-llama-gate-queued");
    let (begun_tx, begun) = mpsc::channel();
    let (go, go_rx) = mpsc::channel();
    let mut inner = FakeSubstrate::new();
    for _ in 0..3 {
        inner.script_reply(ok("r"));
    }
    let slow = Slow {
        inner,
        begun: begun_tx,
        go: go_rx,
    };
    let journal = Journal::open(&dir.join("j.jsonl")).unwrap();
    let images = ImageStore::new(&dir.join("img")).unwrap();
    let mut p = Pager::new(slow, journal, images, Box::new(|| Some(1 << 30)));
    let gguf = write_gguf(&dir, "qwen.gguf", b"weights");
    p.register_model("qwen", &gguf, meta(1000), None).unwrap();
    let agent = p.create_agent("qwen", 100, Some(512), 10_000).unwrap().id;
    let lock_path = dir.join("swap.lock");
    let gate = SwapGateConfig {
        lock_path: lock_path.clone(),
        hold_secs: 5,
        health_origin: None,
    };
    let pager = Arc::new(Mutex::new(p));
    let (port, handle) = serve_shared_with_swap_gate(Arc::clone(&pager), 0, gate);

    let running = thread::spawn(move || http(port, "POST", "/v1/chat/completions", CHAT));
    begun.recv_timeout(Duration::from_secs(5)).unwrap();
    let queued = [
        thread::spawn(move || http(port, "POST", "/v1/chat/completions", CHAT)),
        thread::spawn(move || {
            let body = r#"{"prompt":"hi","max_tokens":8}"#;
            http(port, "POST", &format!("/agents/{agent}/infer"), body)
        }),
    ];
    // Both have passed the first check and wait for the pager.
    thread::sleep(Duration::from_millis(300));
    let lock = hold_lock(&lock_path);
    go.send(()).unwrap();
    assert_eq!(running.join().unwrap().0, 200);

    assert!(
        begun.recv_timeout(Duration::from_millis(500)).is_err(),
        "a queued request ran while the swap held the card"
    );
    assert!(pager.try_lock().is_ok(), "nor does it keep the pager");
    drop(lock);
    go.send(()).unwrap();
    go.send(()).unwrap();
    for request in queued {
        assert_eq!(request.join().unwrap().0, 200);
    }
    handle.shutdown();
}
