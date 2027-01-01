//! The GPU-swap gate without a Basalt origin, which is how the llama.cpp
//! daemon runs it: requests that touch the GPU wait for the swap lock.

mod common;

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use bloomery_core::journal::Journal;
use bloomery_daemon::agents::ImageStore;
use bloomery_daemon::http::{serve_shared_with_swap_gate, ServerHandle};
use bloomery_daemon::pager::Pager;
use bloomery_daemon::swap_gate::SwapGateConfig;
use bloomery_substrate::fake::FakeSubstrate;
use bloomery_substrate::{CtxHandle, InferOptions, ModelHandle, Reply, Substrate, SubstrateError};
use bloomery_swap::lock::SwapLock;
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
        start_basalt: false,
    };
    let (port, handle) = serve_shared_with_swap_gate(Arc::new(Mutex::new(p)), 0, gate);
    (port, handle, lock_path)
}

/// Takes the lock the way `bloomery-swap` does. A bare `flock` here could
/// lose to a request that is looking at the lock at that moment.
fn hold_lock(path: &Path) -> SwapLock {
    SwapLock::acquire(path).unwrap()
}

fn http(port: u16, method: &str, path: &str, body: &str) -> (u16, String) {
    answer(send(port, method, path, "", body))
}

fn send(port: u16, method: &str, path: &str, header: &str, body: &str) -> TcpStream {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n{header}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    stream
}

fn answer(mut stream: TcpStream) -> (u16, String) {
    stream
        .set_read_timeout(Some(Duration::from_secs(8)))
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
    fn infer_with(
        &mut self,
        c: CtxHandle,
        prompt: &str,
        opts: InferOptions<'_>,
    ) -> Result<Reply, SubstrateError> {
        let _ = self.begun.send(());
        let _ = self.go.recv_timeout(Duration::from_secs(5));
        self.inner.infer_with(c, prompt, opts)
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
        start_basalt: false,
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

const INFER: &str = r#"{"prompt":"hi","max_tokens":8}"#;
const AGENT: &str = r#"{"model":"qwen"}"#;

fn new_agent(port: u16) -> String {
    let (status, body) = http(port, "POST", "/agents", AGENT);
    assert_eq!(status, 201, "{body}");
    let agent: serde_json::Value = serde_json::from_str(&body).unwrap();
    agent["id"].as_str().unwrap().to_string()
}

fn status(port: u16) -> serde_json::Value {
    serde_json::from_str(&http(port, "GET", "/status", "").1).unwrap()
}

fn until(what: &str, mut done: impl FnMut() -> bool) {
    let end = Instant::now() + Duration::from_secs(3);
    while !done() {
        assert!(Instant::now() < end, "{what}");
        thread::sleep(Duration::from_millis(10));
    }
}

/// Whoever is behind it gets the turn while the swap still runs.
#[test]
fn a_client_that_leaves_during_a_swap_gives_its_turn_back() {
    let (port, handle, lock_path) = serve("bloomery-llama-gate-left", 60);
    let agent = new_agent(port);
    let lock = hold_lock(&lock_path);
    let infer = format!("/agents/{agent}/infer");
    for (path, body) in [("/v1/chat/completions", CHAT), (infer.as_str(), INFER)] {
        let client = send(port, "POST", path, "", body);
        until("it never had the turn", || {
            status(port)["queue"]["busy"] == true
        });
        drop(client);
        until("it kept the turn", || {
            status(port)["queue"]["busy"] == false
        });
    }
    // This one stands in no line. Nobody would ever hear of its agent.
    let client = send(port, "POST", "/agents", "", AGENT);
    thread::sleep(Duration::from_millis(200));
    drop(client);
    thread::sleep(Duration::from_millis(300));
    drop(lock);
    assert!(handle.drain(Instant::now() + Duration::from_secs(5)));
    handle.shutdown();
    let journal = lock_path.with_file_name("j.jsonl");
    let events = bloomery_core::journal::replay(&journal).unwrap();
    use bloomery_core::journal::Event;
    let made = |e: &&Event| matches!(e, Event::AgentCreated { .. });
    assert_eq!(events.iter().filter(made).count(), 1);
    assert!(!events
        .iter()
        .any(|e| matches!(e, Event::InferStarted { .. })));
}

/// Deleting is done all the same: whoever asked for it wants the agent gone.
#[test]
fn a_delete_waits_out_the_swap_though_its_client_left() {
    let (port, handle, lock_path) = serve("bloomery-llama-gate-delete", 60);
    let agent = new_agent(port);
    let lock = hold_lock(&lock_path);
    let client = send(port, "DELETE", &format!("/agents/{agent}"), "", "");
    until("it never had the turn", || {
        status(port)["queue"]["busy"] == true
    });
    drop(client);
    thread::sleep(Duration::from_millis(300));
    assert_eq!(status(port)["agents"].as_array().unwrap().len(), 1);
    drop(lock);
    until("the agent is still there", || {
        status(port)["agents"].as_array().unwrap().is_empty()
    });
    handle.shutdown();
}

#[test]
fn a_requests_own_limit_counts_during_a_swap() {
    let (port, handle, lock_path) = serve("bloomery-llama-gate-limit", 60);
    let agent = new_agent(port);
    let lock = hold_lock(&lock_path);
    let limit = "X-Bloomery-Max-Wait-Ms: 300\r\n";
    for (method, path, body) in [
        ("POST", "/v1/chat/completions", CHAT),
        ("POST", &format!("/agents/{agent}/infer"), INFER),
        ("DELETE", &format!("/agents/{agent}"), ""),
        ("POST", "/agents", AGENT),
    ] {
        let started = Instant::now();
        let (status, body) = answer(send(port, method, path, limit, body));
        let took = started.elapsed();
        assert_eq!(status, 503, "{method} {path}: {body}");
        assert!(body.contains("queue_timeout"), "{method} {path}: {body}");
        assert!(
            took >= Duration::from_millis(300),
            "{method} {path}: {took:?}"
        );
        assert!(took < Duration::from_secs(3), "{method} {path}: {took:?}");
    }
    let (status, body) = answer(send(
        port,
        "POST",
        "/agents",
        "X-Bloomery-Max-Wait-Ms: soon\r\n",
        AGENT,
    ));
    assert_eq!(status, 400, "{body}");
    drop(lock);
    // Nothing was done for any of them, and a limit is no reason to refuse
    // what need not wait.
    let limit = "X-Bloomery-Max-Wait-Ms: 0\r\n";
    let path = format!("/agents/{agent}");
    assert_eq!(answer(send(port, "POST", "/agents", limit, AGENT)).0, 201);
    assert_eq!(answer(send(port, "DELETE", &path, limit, "")).0, 204);
    handle.shutdown();
}

/// Not the whole limit once more when the turn comes.
#[test]
fn the_line_and_the_swap_share_a_requests_limit() {
    let (port, handle, lock_path) = serve("bloomery-llama-gate-share", 60);
    let _lock = hold_lock(&lock_path);
    let limited = |ms: u32| {
        let limit = format!("X-Bloomery-Max-Wait-Ms: {ms}\r\n");
        send(port, "POST", "/v1/chat/completions", &limit, CHAT)
    };
    let first = limited(1_000);
    until("it never had the turn", || {
        status(port)["queue"]["busy"] == true
    });
    let started = Instant::now();
    let second = limited(1_500);
    assert_eq!(answer(first).0, 503);
    assert_eq!(answer(second).0, 503);
    let took = started.elapsed();
    assert!(took >= Duration::from_millis(1_400), "{took:?}");
    assert!(took < Duration::from_millis(2_200), "{took:?}");
    handle.shutdown();
}
