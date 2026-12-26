//! Native `[models]` Basalt: GPU-swap lock wait, session recovery, and `/health`.
#![cfg(feature = "basalt")]

use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::io::AsRawFd;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use bloomery_core::gguf::parse_model_meta;
use bloomery_daemon::agents::ImageStore;
use bloomery_daemon::http::serve_shared_with_swap_gate;
use bloomery_daemon::pager::Pager;
use bloomery_daemon::swap_gate::SwapGateConfig;
use bloomery_substrate::basalt::{BasaltConfig, BasaltSubstrate};

/// What live Basalt answers for a session its engine does not have.
const UNKNOWN_SESSION: &[u8] =
    br#"{"error":{"type":"server_error","message":"unknown native session"}}"#;

#[derive(Default)]
struct FakeState {
    next_session: u64,
    sessions: HashMap<String, Vec<u8>>,
}

fn start_fake() -> (u16, Arc<Mutex<FakeState>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let state = Arc::new(Mutex::new(FakeState::default()));
    let serve_state = Arc::clone(&state);
    thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let _ = handle(stream, &serve_state);
        }
    });
    thread::sleep(Duration::from_millis(20));
    (port, state)
}

fn handle(mut stream: TcpStream, state: &Arc<Mutex<FakeState>>) -> std::io::Result<()> {
    let mut raw = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        let n = stream.read(&mut buf)?;
        if n == 0 {
            break;
        }
        raw.extend_from_slice(&buf[..n]);
        if let Some(header_end) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            let headers = String::from_utf8_lossy(&raw[..header_end]);
            let len = headers
                .lines()
                .find_map(|line| {
                    let (k, v) = line.split_once(':')?;
                    if k.eq_ignore_ascii_case("content-length") {
                        v.trim().parse().ok()
                    } else {
                        None
                    }
                })
                .unwrap_or(0);
            if raw.len() >= header_end + 4 + len {
                break;
            }
        }
    }
    let header_end = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap_or(0);
    let header = String::from_utf8_lossy(&raw[..header_end]).into_owned();
    let body = raw.get(header_end + 4..).unwrap_or(&[]).to_vec();
    let mut parts = header.lines().next().unwrap_or("").split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("");
    let (status, resp) = route(method, path, &body, state);
    let reply = format!(
        "HTTP/1.1 {status} OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        resp.len()
    );
    stream.write_all(reply.as_bytes())?;
    stream.write_all(&resp)?;
    Ok(())
}

fn route(method: &str, path: &str, body: &[u8], state: &Arc<Mutex<FakeState>>) -> (u16, Vec<u8>) {
    if method == "GET" && path == "/health" {
        return (200, br#"{"loaded":true}"#.to_vec());
    }
    if method == "GET" && path.starts_with("/v1/native/geometry") {
        return (
            200,
            br#"{"kv_bytes_per_token":20480,"running_bytes":1024}"#.to_vec(),
        );
    }
    if method == "POST" && path == "/v1/native/sessions" {
        let mut st = state.lock().unwrap();
        st.next_session += 1;
        let id = format!("s{}", st.next_session);
        st.sessions.insert(id.clone(), b"fresh".to_vec());
        return (200, format!(r#"{{"session_id":"{id}"}}"#).into_bytes());
    }
    if let Some(rest) = path.strip_prefix("/v1/native/sessions/") {
        if method == "DELETE" && !rest.contains('/') {
            state.lock().unwrap().sessions.remove(rest);
            return (204, Vec::new());
        }
        if let Some(id) = rest.strip_suffix("/infer") {
            let mut st = state.lock().unwrap();
            if !st.sessions.contains_key(id) {
                return (500, UNKNOWN_SESSION.to_vec());
            }
            let req: serde_json::Value =
                serde_json::from_slice(body).unwrap_or(serde_json::json!({}));
            let prompt = req.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
            if let Some(entry) = st.sessions.get_mut(id) {
                entry.extend_from_slice(prompt.as_bytes());
            }
            return (
                200,
                br#"{"text":"ok","prompt_tokens":1,"completion_tokens":1}"#.to_vec(),
            );
        }
        if let Some(id) = rest.strip_suffix("/state") {
            let mut st = state.lock().unwrap();
            if method == "GET" {
                return match st.sessions.get(id) {
                    Some(bytes) => (200, bytes.clone()),
                    None => (500, UNKNOWN_SESSION.to_vec()),
                };
            }
            if method == "PUT" {
                if !st.sessions.contains_key(id) {
                    return (500, UNKNOWN_SESSION.to_vec());
                }
                st.sessions.insert(id.to_string(), body.to_vec());
                return (204, Vec::new());
            }
        }
    }
    (404, b"not found".to_vec())
}

fn write_pack(dir: &std::path::Path) -> std::path::PathBuf {
    let path = dir.join("qwen4.basalt");
    bloomery_core::basalt::write_test_pack(
        &path,
        &serde_json::json!({
            "general.architecture": "qwen4exp",
            "qwen4exp.block_count": 40,
            "qwen4exp.attention.head_count": 16,
            "qwen4exp.attention.head_count_kv": 2,
            "qwen4exp.attention.key_length": 256,
            "qwen4exp.context_length": 4096,
            "qwen4exp.full_attention_interval": 4
        }),
    )
    .unwrap();
    path
}

fn scratch_dir(tag: &str) -> std::path::PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "bloomery-native-swap-{}-{seq}-{tag}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn serve_native(
    tag: &str,
    lock_path: std::path::PathBuf,
    basalt_port: u16,
) -> (u16, bloomery_daemon::http::ServerHandle, std::path::PathBuf) {
    let dir = scratch_dir(tag);
    let pack = write_pack(&dir);
    let meta = parse_model_meta(&pack).unwrap();
    let mut substrate = BasaltSubstrate::new(BasaltConfig {
        base_url: Some(format!("http://127.0.0.1:{basalt_port}")),
        ready_wait: Duration::from_secs(2),
        model: "qwen4".into(),
        ..BasaltConfig::default()
    });
    let geo = substrate.prepare(&pack, "qwen4").unwrap();
    let journal = bloomery_core::journal::Journal::open(&dir.join("j.jsonl")).unwrap();
    let images = ImageStore::new(&dir.join("images")).unwrap();
    let mut pager = Pager::new(substrate, journal, images, Box::new(|| Some(1 << 30)));
    pager.register_model("qwen4", &pack, meta, None).unwrap();
    pager
        .apply_measured_geometry("qwen4", geo.kv_bytes_per_token, geo.running_bytes)
        .unwrap();
    pager.set_allow_unprofiled(true);
    let gate = SwapGateConfig {
        lock_path,
        hold_secs: 5,
        health_origin: Some(format!("http://127.0.0.1:{basalt_port}")),
        start_basalt: false,
    };
    let (port, mut handle) = serve_shared_with_swap_gate(Arc::new(Mutex::new(pager)), 0, gate);
    handle.set_scratch_dir(dir.clone());
    (port, handle, dir)
}

fn http(addr: &str, method: &str, path: &str, body: &str) -> (u16, String) {
    http_timeout(addr, method, path, body, Duration::from_secs(8))
}

/// A `/v1` chat bound to the agent `id`.
fn http_as(addr: &str, id: &str, body: &str) -> (u16, String) {
    let head = format!("POST /v1/chat/completions HTTP/1.1\r\nX-Bloomery-Agent: {id}");
    send(addr, &head, body, Duration::from_secs(8))
}

fn http_timeout(
    addr: &str,
    method: &str,
    path: &str,
    body: &str,
    timeout: Duration,
) -> (u16, String) {
    send(addr, &format!("{method} {path} HTTP/1.1"), body, timeout)
}

fn send(addr: &str, head: &str, body: &str, timeout: Duration) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream.set_read_timeout(Some(timeout)).ok();
    stream.set_write_timeout(Some(timeout)).ok();
    write!(
        stream,
        "{head}\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut buf = String::new();
    stream.read_to_string(&mut buf).unwrap();
    let status: u16 = buf.split_whitespace().nth(1).unwrap().parse().unwrap();
    let body = buf
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.to_string())
        .unwrap_or_default();
    (status, body)
}

fn hold_lock(path: &std::path::Path) -> std::fs::File {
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

#[test]
fn native_chat_waits_while_swap_lock_is_held_then_succeeds() {
    let (basalt_port, _) = start_fake();
    let lock_path = scratch_dir("lock-wait").join("swap.lock");
    let lock_file = hold_lock(&lock_path);
    let (port, handle, _) = serve_native("wait", lock_path, basalt_port);
    let done = Arc::new(AtomicBool::new(false));
    let done2 = Arc::clone(&done);
    let addr = format!("127.0.0.1:{port}");
    let worker = thread::spawn(move || {
        let req = r#"{"model":"qwen4","messages":[{"role":"user","content":"hi"}]}"#;
        let result = http(&addr, "POST", "/v1/chat/completions", req);
        done2.store(true, Ordering::SeqCst);
        result
    });
    thread::sleep(Duration::from_millis(400));
    assert!(
        !done.load(Ordering::SeqCst),
        "native chat must wait while the swap lock is held"
    );
    unsafe {
        libc::flock(lock_file.as_raw_fd(), libc::LOCK_UN);
    }
    let (st, body) = worker.join().unwrap();
    assert_eq!(st, 200, "{body}");
    assert!(body.contains("ok"), "{body}");
    handle.shutdown();
}

/// The point of the whole exchange: the swap holds the lock, has the daemon
/// save its agents, and stops Basalt. The agent then goes on where it was.
#[test]
fn an_agent_released_before_a_swap_remembers_after_it() {
    let (basalt_port, state) = start_fake();
    let lock_path = scratch_dir("release").join("swap.lock");
    let (port, handle, _) = serve_native("release", lock_path.clone(), basalt_port);
    let addr = format!("127.0.0.1:{port}");
    let (st, body) = http(&addr, "POST", "/agents", r#"{"model":"qwen4"}"#);
    assert_eq!(st, 201, "{body}");
    let id = serde_json::from_str::<serde_json::Value>(&body).unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();
    let infer = format!("/agents/{id}/infer");
    let (st, body) = http(
        &addr,
        "POST",
        &infer,
        r#"{"prompt":"HERON","max_tokens":4}"#,
    );
    assert_eq!(st, 200, "{body}");

    let lock_file = hold_lock(&lock_path);
    let started = Instant::now();
    let (st, body) = http(&addr, "POST", "/gpu/release", r#"{"wait_ms":1000}"#);
    assert_eq!(st, 200, "{body}");
    assert!(
        started.elapsed() < Duration::from_secs(1),
        "the release waited for the swap that asked for it"
    );
    let done: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(done["saved"], serde_json::json!([id]));
    assert_eq!(
        done["unloaded"],
        serde_json::json!([]),
        "the swap stops Basalt, not the daemon"
    );
    assert!(state.lock().unwrap().sessions.is_empty());

    // Basalt comes back with no sessions, and the swap lets go.
    drop(lock_file);
    let (st, body) = http(
        &addr,
        "POST",
        &infer,
        r#"{"prompt":"+more","max_tokens":4}"#,
    );
    assert_eq!(st, 200, "{body}");
    let sessions: Vec<Vec<u8>> = state.lock().unwrap().sessions.values().cloned().collect();
    assert_eq!(sessions, [b"freshHERON+more".to_vec()]);
    handle.shutdown();
}

#[test]
fn native_status_models_and_health_stay_up_while_swap_lock_is_held() {
    let (basalt_port, _) = start_fake();
    let lock_path = scratch_dir("lock-read").join("swap.lock");
    let lock_file = hold_lock(&lock_path);
    let (port, handle, _) = serve_native("reads", lock_path, basalt_port);
    let addr = format!("127.0.0.1:{port}");
    let chat_addr = addr.clone();
    let chat = thread::spawn(move || {
        let req = r#"{"model":"qwen4","messages":[{"role":"user","content":"hi"}]}"#;
        http(&chat_addr, "POST", "/v1/chat/completions", req)
    });
    thread::sleep(Duration::from_millis(200));

    let started = Instant::now();
    let (st, body) = http_timeout(&addr, "GET", "/status", "", Duration::from_secs(2));
    assert_eq!(st, 200, "{body}");
    let (st, body) = http_timeout(&addr, "GET", "/v1/models", "", Duration::from_secs(2));
    assert_eq!(st, 200, "{body}");
    let (st, body) = http_timeout(&addr, "GET", "/health", "", Duration::from_secs(2));
    assert_eq!(st, 200, "{body}");
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "read endpoints waited behind the swap lock"
    );

    unsafe {
        libc::flock(lock_file.as_raw_fd(), libc::LOCK_UN);
    }
    let (st, body) = chat.join().unwrap();
    assert_eq!(st, 200, "{body}");
    handle.shutdown();
}

#[test]
fn native_chat_recovers_after_basalt_drops_prior_sessions() {
    let (basalt_port, state) = start_fake();
    let lock_path = scratch_dir("session-drop").join("swap.lock");
    let (port, handle, _) = serve_native("recover", lock_path, basalt_port);
    let addr = format!("127.0.0.1:{port}");
    let req = r#"{"model":"qwen4","messages":[{"role":"user","content":"hi"}]}"#;
    let (st, body) = http(&addr, "POST", "/v1/chat/completions", req);
    assert_eq!(st, 200, "{body}");

    state.lock().unwrap().sessions.clear();
    let (st, body) = http(&addr, "POST", "/v1/chat/completions", req);
    assert_eq!(
        st, 200,
        "chat must recover after Basalt dropped sessions: {body}"
    );
    handle.shutdown();
}

fn json(body: &str) -> serde_json::Value {
    serde_json::from_str(body).unwrap_or_else(|e| panic!("{e}: {body}"))
}

/// An engine crash or a swap under a live agent, seen from both APIs: one
/// 410 each, then a working agent that starts empty.
#[test]
fn a_named_agent_hears_once_that_its_memory_is_lost() {
    let (basalt_port, state) = start_fake();
    let lock_path = scratch_dir("lost-agent").join("swap.lock");
    let (port, handle, _) = serve_native("lost-agent", lock_path, basalt_port);
    let addr = format!("127.0.0.1:{port}");
    let (st, body) = http(
        &addr,
        "POST",
        "/agents",
        r#"{"model":"qwen4","window_cap":128}"#,
    );
    assert_eq!(st, 201, "{body}");
    let id = json(&body)["id"].as_str().unwrap().to_string();
    let infer = format!("/agents/{id}/infer");
    let ask = r#"{"prompt":"hi","max_tokens":8}"#;
    assert_eq!(http(&addr, "POST", &infer, ask).0, 200);

    state.lock().unwrap().sessions.clear();
    let (st, body) = http(&addr, "POST", &infer, ask);
    assert_eq!(st, 410, "{body}");
    assert_eq!(json(&body)["error"], "agent_memory_lost");
    assert_eq!(json(&body)["agent"], id.as_str());
    assert_eq!(http(&addr, "POST", &infer, ask).0, 200);

    state.lock().unwrap().sessions.clear();
    let chat = r#"{"model":"qwen4","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#;
    let (st, body) = http_as(&addr, &id, chat);
    assert_eq!(st, 410, "{body}");
    assert_eq!(json(&body)["error"]["code"], "agent_memory_lost");
    assert_eq!(http_as(&addr, &id, chat).0, 200);

    state.lock().unwrap().sessions.clear();
    let (st, body) = http(&addr, "DELETE", &format!("/agents/{id}"), "");
    assert_eq!(st, 204, "{body}");
    handle.shutdown();
}

#[test]
fn native_health_answers_without_passthrough() {
    let (basalt_port, _) = start_fake();
    let lock_path = scratch_dir("health").join("swap.lock");
    let (port, handle, _) = serve_native("health", lock_path, basalt_port);
    let addr = format!("127.0.0.1:{port}");
    let (st, body) = http(&addr, "GET", "/health", "");
    assert_eq!(st, 200, "{body}");
    assert!(
        body.contains("ok") || body.contains("loaded"),
        "native /health should return a JSON health document: {body}"
    );
    handle.shutdown();
}
