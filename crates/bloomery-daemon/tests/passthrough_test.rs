//! Transparent Basalt passthrough: unchanged bodies, incremental SSE, and a
//! chat request held while a swap has Basalt stopped.

use bloomery_daemon::passthrough::PassthroughConfig;
use bloomery_daemon::test_support::serve_fake_with_passthrough;
use std::fs::OpenOptions;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::io::AsRawFd;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

/// A port nothing listens on, from below the range the system picks ports
/// from by itself. A port from that range can be taken by a parallel test's
/// connection before this test gets to listen on it.
fn free_port() -> u16 {
    use std::sync::atomic::AtomicU16;
    static NEXT: AtomicU16 = AtomicU16::new(0);
    loop {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        // Spread the test binaries that run at the same time.
        let start = (std::process::id() % 200) as u16 * 100;
        let port = 10_000 + start.wrapping_add(n) % 20_000;
        if TcpListener::bind(("127.0.0.1", port)).is_ok() {
            return port;
        }
    }
}

fn cfg(basalt_port: u16, lock_path: PathBuf) -> PassthroughConfig {
    PassthroughConfig {
        enabled: true,
        base_url: format!("http://127.0.0.1:{basalt_port}/v1"),
        model: "Qwen4-35B-A3B".into(),
        lock_path,
        hold_secs: 8,
        ..PassthroughConfig::default()
    }
}

fn read_http_request(stream: &mut TcpStream) -> Option<(String, String)> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 1024];
    loop {
        let n = stream.read(&mut tmp).ok()?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
        if buf.windows(4).any(|w| w == b"\r\n\r\n") {
            break;
        }
    }
    if buf.is_empty() {
        return None;
    }
    let req = String::from_utf8_lossy(&buf);
    let (head, body) = req.split_once("\r\n\r\n").unwrap_or((req.as_ref(), ""));
    let path = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .unwrap_or("/")
        .to_string();
    Some((path, body.to_string()))
}

fn spawn_basalt(
    port: u16,
    handler: impl Fn(&str, &str) -> (u16, &'static str, String) + Send + 'static,
) {
    thread::spawn(move || {
        let listener = TcpListener::bind(("127.0.0.1", port)).expect("bind fake basalt");
        listener.set_nonblocking(false).ok();
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let Some((path, body)) = read_http_request(&mut stream) else {
                continue;
            };
            let (status, content_type, resp_body) = handler(&path, &body);
            let resp = format!(
                "HTTP/1.1 {status} OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                resp_body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
        }
    });
    thread::sleep(Duration::from_millis(50));
}

fn http(addr: &str, method: &str, path: &str, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut buf = String::new();
    s.read_to_string(&mut buf).unwrap();
    let status: u16 = buf.split_whitespace().nth(1).unwrap().parse().unwrap();
    let body = buf
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.to_string())
        .unwrap_or_default();
    (status, body)
}

#[test]
fn models_and_chat_are_forwarded_without_rewriting() {
    let basalt_port = free_port();
    let models_body = r#"{"object":"list","data":[{"id":"Qwen4-35B-A3B","object":"model"}]}"#;
    let chat_body = r#"{"id":"chatcmpl-1","model":"Qwen4-35B-A3B","choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"generate_image","arguments":"{}"}}],"reasoning":"keep me"}}]}"#;
    spawn_basalt(basalt_port, move |path, body| {
        if path == "/v1/models" {
            (200, "application/json", models_body.to_string())
        } else {
            assert!(
                body.contains("Qwen4-35B-A3B"),
                "forwarded chat body lost the model id: {body}"
            );
            (200, "application/json", chat_body.to_string())
        }
    });
    let lock = std::env::temp_dir().join(format!("bloomery-pt-lock-{}", std::process::id()));
    let (port, handle) = serve_fake_with_passthrough(cfg(basalt_port, lock));
    let addr = format!("127.0.0.1:{port}");

    let (st, body) = http(&addr, "GET", "/v1/models", "");
    assert_eq!(st, 200);
    assert_eq!(body, models_body);

    let req = r#"{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"generate_image"}}]}"#;
    let (st, body) = http(&addr, "POST", "/v1/chat/completions", req);
    assert_eq!(st, 200);
    assert_eq!(body, chat_body);
    handle.shutdown();
}

#[test]
fn other_bloomery_models_keep_pager_v1_behavior() {
    let basalt_port = free_port();
    spawn_basalt(basalt_port, |_path, _body| {
        (500, "application/json", "basalt should not see this".into())
    });
    let lock = std::env::temp_dir().join(format!("bloomery-pt-other-{}", std::process::id()));
    let (port, handle) = serve_fake_with_passthrough(cfg(basalt_port, lock));
    let addr = format!("127.0.0.1:{port}");
    let req = r#"{"model":"qwen","messages":[{"role":"user","content":"hi"}]}"#;
    let (st, body) = http(&addr, "POST", "/v1/chat/completions", req);
    assert_eq!(st, 200, "{body}");
    assert!(
        body.contains("\"content\":\"ok\"") || body.contains("ok"),
        "{body}"
    );
    handle.shutdown();
}

#[test]
fn streaming_sse_is_forwarded_incrementally() {
    let basalt_port = free_port();
    thread::spawn(move || {
        let listener = TcpListener::bind(("127.0.0.1", basalt_port)).unwrap();
        let mut stream = loop {
            let (mut stream, _) = listener.accept().unwrap();
            if read_http_request(&mut stream).is_some() {
                break stream;
            }
        };
        let headers =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
        stream.write_all(headers.as_bytes()).unwrap();
        stream
            .write_all(b"data: {\"choices\":[{\"delta\":{\"content\":\"hel\"}}]}\n\n")
            .unwrap();
        stream.flush().unwrap();
        thread::sleep(Duration::from_millis(400));
        stream
            .write_all(b"data: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\n")
            .unwrap();
        stream.write_all(b"data: [DONE]\n\n").unwrap();
    });
    thread::sleep(Duration::from_millis(50));
    let lock = std::env::temp_dir().join(format!("bloomery-pt-stream-{}", std::process::id()));
    let (port, handle) = serve_fake_with_passthrough(cfg(basalt_port, lock));
    let mut client = TcpStream::connect(format!("127.0.0.1:{port}")).unwrap();
    let req =
        r#"{"model":"Qwen4-35B-A3B","stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
    write!(
        client,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{req}",
        req.len()
    )
    .unwrap();
    client
        .set_read_timeout(Some(Duration::from_millis(250)))
        .unwrap();
    let start = Instant::now();
    let mut got = Vec::new();
    let mut tmp = [0u8; 1024];
    loop {
        match client.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => {
                got.extend_from_slice(&tmp[..n]);
                if String::from_utf8_lossy(&got).contains("hel") {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    let first = String::from_utf8_lossy(&got);
    assert!(
        first.contains("hel"),
        "first SSE chunk should arrive before the delayed second chunk: {first}"
    );
    assert!(
        start.elapsed() < Duration::from_millis(350),
        "streaming was buffered: {:?}",
        start.elapsed()
    );
    client
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let _ = client.read_to_end(&mut got);
    let all = String::from_utf8_lossy(&got);
    assert!(all.contains("lo"), "{all}");
    assert!(all.contains("[DONE]"), "{all}");
    handle.shutdown();
}

fn chunked(data: &[u8]) -> Vec<u8> {
    let mut out = format!("{:x}\r\n", data.len()).into_bytes();
    out.extend_from_slice(data);
    out.extend_from_slice(b"\r\n");
    out
}

#[test]
fn streaming_sse_finishes_when_basalt_finishes_without_closing() {
    let basalt_port = free_port();
    let hold_open = Arc::new(AtomicBool::new(true));
    let hold_open_server = Arc::clone(&hold_open);
    thread::spawn(move || {
        let listener = TcpListener::bind(("127.0.0.1", basalt_port)).unwrap();
        let mut stream = loop {
            let (mut stream, _) = listener.accept().unwrap();
            if read_http_request(&mut stream).is_some() {
                break stream;
            }
        };
        let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n";
        stream.write_all(headers.as_bytes()).unwrap();
        stream
            .write_all(&chunked(
                b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n",
            ))
            .unwrap();
        stream.write_all(&chunked(b"data: [DONE]\n\n")).unwrap();
        stream.write_all(b"0\r\n\r\n").unwrap();
        stream.flush().unwrap();
        let start = Instant::now();
        while hold_open_server.load(Ordering::SeqCst) && start.elapsed() < Duration::from_secs(8) {
            thread::sleep(Duration::from_millis(50));
        }
    });
    thread::sleep(Duration::from_millis(50));
    let lock = std::env::temp_dir().join(format!("bloomery-pt-stream-end-{}", std::process::id()));
    let (port, handle) = serve_fake_with_passthrough(cfg(basalt_port, lock));
    let mut client = TcpStream::connect(format!("127.0.0.1:{port}")).unwrap();
    let req =
        r#"{"model":"Qwen4-35B-A3B","stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
    write!(
        client,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{req}",
        req.len()
    )
    .unwrap();
    client
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let start = Instant::now();
    let mut got = Vec::new();
    client
        .read_to_end(&mut got)
        .expect("passthrough must finish the streamed response when Basalt finishes it");
    hold_open.store(false, Ordering::SeqCst);
    let all = String::from_utf8_lossy(&got);
    assert!(all.contains("hi"), "{all}");
    assert!(all.contains("[DONE]"), "{all}");
    assert!(
        start.elapsed() < Duration::from_secs(2),
        "stream stayed open after Basalt finished: {:?}",
        start.elapsed()
    );
    handle.shutdown();
}

#[test]
fn http10_sse_closes_http11_keepalive_client_after_done() {
    let basalt_port = free_port();
    let hold_open = Arc::new(AtomicBool::new(true));
    let hold_open_server = Arc::clone(&hold_open);
    thread::spawn(move || {
        let listener = TcpListener::bind(("127.0.0.1", basalt_port)).unwrap();
        let mut stream = loop {
            let (mut stream, _) = listener.accept().unwrap();
            if read_http_request(&mut stream).is_some() {
                break stream;
            }
        };
        // Real Basalt answers HTTP/1.0 with no chunking and no Content-Length.
        let headers = "HTTP/1.0 200 OK\r\nContent-Type: text/event-stream\r\n\r\n";
        stream.write_all(headers.as_bytes()).unwrap();
        stream
            .write_all(b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n")
            .unwrap();
        stream.write_all(b"data: [DONE]\n\n").unwrap();
        stream.flush().unwrap();
        let start = Instant::now();
        while hold_open_server.load(Ordering::SeqCst) && start.elapsed() < Duration::from_secs(8) {
            thread::sleep(Duration::from_millis(50));
        }
    });
    thread::sleep(Duration::from_millis(50));
    let lock = std::env::temp_dir().join(format!(
        "bloomery-pt-http10-keepalive-{}",
        std::process::id()
    ));
    let (port, handle) = serve_fake_with_passthrough(cfg(basalt_port, lock));
    let mut client = TcpStream::connect(format!("127.0.0.1:{port}")).unwrap();
    let req =
        r#"{"model":"Qwen4-35B-A3B","stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
    write!(
        client,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{req}",
        req.len()
    )
    .unwrap();
    client
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let start = Instant::now();
    let mut got = Vec::new();
    client.read_to_end(&mut got).expect(
        "HTTP/1.1 keep-alive client connection must end promptly after Basalt finishes the stream",
    );
    hold_open.store(false, Ordering::SeqCst);
    let all = String::from_utf8_lossy(&got);
    assert!(all.contains("hi"), "{all}");
    assert!(all.contains("[DONE]"), "{all}");
    assert!(
        start.elapsed() < Duration::from_secs(2),
        "client connection stayed open after [DONE]: {:?}",
        start.elapsed()
    );
    handle.shutdown();
}

#[test]
fn chat_request_is_held_until_basalt_returns_from_swap() {
    let basalt_port = free_port();
    let lock_path = std::env::temp_dir().join(format!(
        "bloomery-pt-hold-{}-{}",
        std::process::id(),
        basalt_port
    ));
    let lock_file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)
        .unwrap();
    let rc = unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    assert_eq!(rc, 0);

    let (port, handle) = serve_fake_with_passthrough(cfg(basalt_port, lock_path.clone()));
    let done = Arc::new(AtomicBool::new(false));
    let done2 = Arc::clone(&done);
    let addr = format!("127.0.0.1:{port}");
    let worker = thread::spawn(move || {
        let req = r#"{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"hi"}]}"#;
        let result = http(&addr, "POST", "/v1/chat/completions", req);
        done2.store(true, Ordering::SeqCst);
        result
    });
    thread::sleep(Duration::from_millis(400));
    assert!(
        !done.load(Ordering::SeqCst),
        "request must be held while the swap lock is held and Basalt is down"
    );

    spawn_basalt(basalt_port, |_path, body| {
        assert!(body.contains("Qwen4-35B-A3B"));
        (
            200,
            "application/json",
            r#"{"model":"Qwen4-35B-A3B","choices":[{"message":{"content":"back"}}]}"#.into(),
        )
    });
    unsafe {
        libc::flock(lock_file.as_raw_fd(), libc::LOCK_UN);
    }
    let (st, body) = worker.join().unwrap();
    assert_eq!(st, 200, "{body}");
    assert!(body.contains("back"), "{body}");
    handle.shutdown();
}

#[test]
fn new_chat_waits_while_swap_lock_is_held_even_if_basalt_is_up() {
    let basalt_port = free_port();
    spawn_basalt(basalt_port, |_path, body| {
        assert!(body.contains("Qwen4-35B-A3B"));
        (
            200,
            "application/json",
            r#"{"model":"Qwen4-35B-A3B","choices":[{"message":{"content":"after-drain"}}]}"#.into(),
        )
    });
    let lock_path = std::env::temp_dir().join(format!(
        "bloomery-pt-drain-{}-{}",
        std::process::id(),
        basalt_port
    ));
    let lock_file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)
        .unwrap();
    let rc = unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    assert_eq!(rc, 0);

    let (port, handle) = serve_fake_with_passthrough(cfg(basalt_port, lock_path.clone()));
    let done = Arc::new(AtomicBool::new(false));
    let done2 = Arc::clone(&done);
    let addr = format!("127.0.0.1:{port}");
    let worker = thread::spawn(move || {
        let req = r#"{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"hi"}]}"#;
        let result = http(&addr, "POST", "/v1/chat/completions", req);
        done2.store(true, Ordering::SeqCst);
        result
    });
    thread::sleep(Duration::from_millis(400));
    assert!(
        !done.load(Ordering::SeqCst),
        "new chats must wait while the swap lock is held, even if Basalt is still up"
    );

    unsafe {
        libc::flock(lock_file.as_raw_fd(), libc::LOCK_UN);
    }
    let (st, body) = worker.join().unwrap();
    assert_eq!(st, 200, "{body}");
    assert!(body.contains("after-drain"), "{body}");
    handle.shutdown();
}

#[test]
fn abandoned_swap_restore_brings_basalt_back_without_a_manual_start() {
    let basalt_port = free_port();
    let dir = std::env::temp_dir().join(format!(
        "bloomery-pt-crash-{}-{}",
        std::process::id(),
        basalt_port
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let lock_path = dir.join("swap.lock");
    let launcher = dir.join("start-basalt.sh");
    let script = format!(
        "#!/bin/sh\npython3 - <<'PY'\nimport socket\ns=socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\ns.bind(('127.0.0.1', {basalt_port})); s.listen(16)\nwhile True:\n    c,a=s.accept(); c.close()\nPY\n"
    );
    std::fs::write(&launcher, script).unwrap();
    let mut perms = std::fs::metadata(&launcher).unwrap().permissions();
    std::os::unix::fs::PermissionsExt::set_mode(&mut perms, 0o755);
    std::fs::set_permissions(&launcher, perms).unwrap();

    let journal = serde_json::json!({
        "basalt_was_running": true,
        "started_comfy": false,
        "basalt_host": "127.0.0.1",
        "basalt_port": basalt_port,
        "basalt_launcher": launcher,
        "basalt_log": dir.join("basalt.log"),
        "comfy_host": "127.0.0.1",
        "comfy_port": free_port(),
        "ready_wait_secs": 5,
        "stop_wait_secs": 2,
        "poll_ms": 50
    });
    let journal: bloomery_swap::journal::RestoreJournal = serde_json::from_value(journal).unwrap();
    bloomery_swap::journal::write_journal(&lock_path.with_extension("restore"), &journal).unwrap();
    // The daemon runs only the launcher its own swap config names.
    std::env::set_var("BLOOMERY_SWAP_BASALT_LAUNCHER", &launcher);

    let (_port, handle) = serve_fake_with_passthrough(cfg(basalt_port, lock_path.clone()));
    let deadline = Instant::now() + Duration::from_secs(6);
    loop {
        if TcpStream::connect(("127.0.0.1", basalt_port)).is_ok() {
            break;
        }
        if Instant::now() >= deadline {
            handle.shutdown();
            panic!("daemon did not restore Basalt after an abandoned swap");
        }
        thread::sleep(Duration::from_millis(50));
    }
    handle.shutdown();
}

#[test]
fn health_and_props_are_forwarded_to_basalt() {
    let basalt_port = free_port();
    let health_body = r#"{"status":"ok"}"#;
    let props_body = r#"{"model_path":"/models/qwen.gguf","total_slots":1}"#;
    spawn_basalt(basalt_port, move |path, _body| {
        if path == "/health" {
            (200, "application/json", health_body.to_string())
        } else if path == "/props" {
            (200, "application/json", props_body.to_string())
        } else {
            (
                500,
                "application/json",
                format!("unexpected basalt path {path}"),
            )
        }
    });
    let lock = std::env::temp_dir().join(format!("bloomery-pt-health-{}", std::process::id()));
    let (port, handle) = serve_fake_with_passthrough(cfg(basalt_port, lock));
    let addr = format!("127.0.0.1:{port}");

    let (st, body) = http(&addr, "GET", "/health", "");
    assert_eq!(st, 200, "{body}");
    assert_eq!(body, health_body);

    let (st, body) = http(&addr, "GET", "/props", "");
    assert_eq!(st, 200, "{body}");
    assert_eq!(body, props_body);

    let (st, body) = http(&addr, "GET", "/status", "");
    assert_eq!(st, 200, "bloomery /status must stay local: {body}");
    assert!(
        !body.contains("model_path"),
        "bloomery /status was forwarded to Basalt: {body}"
    );
    handle.shutdown();
}

#[test]
fn held_chats_do_not_exhaust_daemon_request_handling() {
    let basalt_port = free_port();
    let lock_path = std::env::temp_dir().join(format!(
        "bloomery-pt-workers-{}-{}",
        std::process::id(),
        basalt_port
    ));
    let lock_file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)
        .unwrap();
    let rc = unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    assert_eq!(rc, 0);

    let (port, handle) = serve_fake_with_passthrough(cfg(basalt_port, lock_path.clone()));
    let addr = format!("127.0.0.1:{port}");
    let mut workers = Vec::new();
    for _ in 0..5 {
        let addr = addr.clone();
        workers.push(thread::spawn(move || {
            let req = r#"{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"hi"}]}"#;
            http(&addr, "POST", "/v1/chat/completions", req)
        }));
    }
    thread::sleep(Duration::from_millis(400));

    let status_addr = addr.clone();
    let (tx, rx) = std::sync::mpsc::channel();
    thread::spawn(move || {
        let result = http(&status_addr, "GET", "/status", "");
        let _ = tx.send(result);
    });
    let status = rx.recv_timeout(Duration::from_secs(2));
    assert!(
        status.is_ok(),
        "held chats exhausted the daemon workers; /status did not answer"
    );
    let (st, body) = status.unwrap();
    assert_eq!(st, 200, "{body}");

    spawn_basalt(basalt_port, |_path, body| {
        assert!(body.contains("Qwen4-35B-A3B"));
        (
            200,
            "application/json",
            r#"{"model":"Qwen4-35B-A3B","choices":[{"message":{"content":"back"}}]}"#.into(),
        )
    });
    unsafe {
        libc::flock(lock_file.as_raw_fd(), libc::LOCK_UN);
    }
    for worker in workers {
        let (st, body) = worker.join().unwrap();
        assert_eq!(st, 200, "{body}");
        assert!(body.contains("back"), "{body}");
    }
    handle.shutdown();
}

#[test]
fn forwarded_chats_do_not_exhaust_daemon_request_handling() {
    let basalt_port = free_port();
    thread::spawn(move || {
        let listener = TcpListener::bind(("127.0.0.1", basalt_port)).expect("bind fake basalt");
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let Some((_path, body)) = read_http_request(&mut stream) else {
                continue;
            };
            thread::sleep(Duration::from_millis(800));
            let resp_body =
                r#"{"model":"Qwen4-35B-A3B","choices":[{"message":{"content":"slow"}}]}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                resp_body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = body;
        }
    });
    thread::sleep(Duration::from_millis(50));
    let lock = std::env::temp_dir().join(format!(
        "bloomery-pt-forward-workers-{}",
        std::process::id()
    ));
    let (port, handle) = serve_fake_with_passthrough(cfg(basalt_port, lock));
    let addr = format!("127.0.0.1:{port}");
    let mut workers = Vec::new();
    for _ in 0..5 {
        let addr = addr.clone();
        workers.push(thread::spawn(move || {
            let req = r#"{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"hi"}]}"#;
            http(&addr, "POST", "/v1/chat/completions", req)
        }));
    }
    thread::sleep(Duration::from_millis(200));

    let status_addr = addr.clone();
    let (tx, rx) = std::sync::mpsc::channel();
    thread::spawn(move || {
        let result = http(&status_addr, "GET", "/status", "");
        let _ = tx.send(result);
    });
    let status = rx.recv_timeout(Duration::from_secs(2));
    assert!(
        status.is_ok(),
        "forwarded chats exhausted the daemon workers; /status did not answer"
    );
    let (st, body) = status.unwrap();
    assert_eq!(st, 200, "{body}");

    for worker in workers {
        let (st, body) = worker.join().unwrap();
        assert_eq!(st, 200, "{body}");
        assert!(body.contains("slow"), "{body}");
    }
    handle.shutdown();
}

fn http_timeout(
    addr: &str,
    method: &str,
    path: &str,
    body: &str,
    timeout: Duration,
) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(timeout)).unwrap();
    s.set_write_timeout(Some(timeout)).unwrap();
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut buf = String::new();
    s.read_to_string(&mut buf)
        .unwrap_or_else(|_| panic!("{method} {path} did not answer within {timeout:?}"));
    let status: u16 = buf.split_whitespace().nth(1).unwrap().parse().unwrap();
    let body = buf
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.to_string())
        .unwrap_or_default();
    (status, body)
}

#[test]
fn read_endpoints_are_not_blocked_by_held_or_forwarded_chats() {
    let basalt_port = free_port();
    let lock_path = std::env::temp_dir().join(format!(
        "bloomery-pt-read-held-{}-{}",
        std::process::id(),
        basalt_port
    ));
    let lock_file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)
        .unwrap();
    let rc = unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    assert_eq!(rc, 0);

    let (port, handle) = serve_fake_with_passthrough(cfg(basalt_port, lock_path.clone()));
    let addr = format!("127.0.0.1:{port}");
    let chat_addr = addr.clone();
    let held = thread::spawn(move || {
        let req = r#"{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"hi"}]}"#;
        http(&chat_addr, "POST", "/v1/chat/completions", req)
    });
    thread::sleep(Duration::from_millis(300));

    let start = Instant::now();
    let (st, body) = http_timeout(&addr, "GET", "/health", "", Duration::from_secs(2));
    assert!(
        start.elapsed() < Duration::from_secs(2),
        "held chat delayed GET /health for {:?}",
        start.elapsed()
    );
    assert_eq!(
        st, 502,
        "GET /health must report Basalt down during a swap instead of waiting: {body}"
    );

    unsafe {
        libc::flock(lock_file.as_raw_fd(), libc::LOCK_UN);
    }
    handle.shutdown();
    let _ = held.join();

    let basalt_port = free_port();
    thread::spawn(move || {
        let listener = TcpListener::bind(("127.0.0.1", basalt_port)).expect("bind fake basalt");
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            thread::spawn(move || {
                let Some((path, _body)) = read_http_request(&mut stream) else {
                    return;
                };
                if path == "/health" {
                    let resp_body = r#"{"status":"ok"}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                        resp_body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    return;
                }
                thread::sleep(Duration::from_millis(1500));
                let resp_body =
                    r#"{"model":"Qwen4-35B-A3B","choices":[{"message":{"content":"slow"}}]}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                    resp_body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
            });
        }
    });
    thread::sleep(Duration::from_millis(50));
    let lock =
        std::env::temp_dir().join(format!("bloomery-pt-read-forward-{}", std::process::id()));
    let (port, handle) = serve_fake_with_passthrough(cfg(basalt_port, lock));
    let addr = format!("127.0.0.1:{port}");
    let chat_addr = addr.clone();
    let chat = thread::spawn(move || {
        let req = r#"{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"hi"}]}"#;
        http(&chat_addr, "POST", "/v1/chat/completions", req)
    });
    thread::sleep(Duration::from_millis(200));

    let start = Instant::now();
    let (st, body) = http_timeout(&addr, "GET", "/health", "", Duration::from_secs(1));
    assert_eq!(st, 200, "{body}");
    assert!(body.contains("ok"), "{body}");
    assert!(
        start.elapsed() < Duration::from_millis(800),
        "in-flight chat delayed GET /health for {:?}",
        start.elapsed()
    );

    let (st, body) = chat.join().unwrap();
    assert_eq!(st, 200, "{body}");
    handle.shutdown();
}

#[test]
fn passthrough_forwards_llama_cpp_openai_chat() {
    let engine_port = free_port();
    spawn_basalt(engine_port, |path, body| {
        if path == "/v1/models" {
            (
                200,
                "application/json",
                r#"{"object":"list","data":[{"id":"local-gguf","object":"model"}]}"#.into(),
            )
        } else {
            assert!(body.contains("local-gguf"), "{body}");
            (
                200,
                "application/json",
                r#"{"model":"local-gguf","choices":[{"message":{"content":"from-llama"}}]}"#.into(),
            )
        }
    });
    let lock = std::env::temp_dir().join(format!("bloomery-pt-llama-{}", std::process::id()));
    let mut cfg = cfg(engine_port, lock);
    cfg.model = "local-gguf".into();
    let (port, handle) = serve_fake_with_passthrough(cfg);
    let addr = format!("127.0.0.1:{port}");
    let req = r#"{"model":"local-gguf","messages":[{"role":"user","content":"hi"}]}"#;
    let (st, body) = http(&addr, "POST", "/v1/chat/completions", req);
    assert_eq!(st, 200, "{body}");
    assert!(body.contains("from-llama"), "{body}");
    handle.shutdown();
}

#[test]
fn passthrough_forwards_ollama_openai_chat() {
    let engine_port = free_port();
    spawn_basalt(engine_port, |path, body| {
        if path == "/v1/models" {
            (
                200,
                "application/json",
                r#"{"object":"list","data":[{"id":"llama3.2","object":"model"}]}"#.into(),
            )
        } else {
            assert!(body.contains("llama3.2"), "{body}");
            (
                200,
                "application/json",
                r#"{"model":"llama3.2","choices":[{"message":{"content":"from-ollama"}}]}"#.into(),
            )
        }
    });
    let lock = std::env::temp_dir().join(format!("bloomery-pt-ollama-{}", std::process::id()));
    let mut cfg = cfg(engine_port, lock);
    cfg.model = "llama3.2".into();
    let (port, handle) = serve_fake_with_passthrough(cfg);
    let addr = format!("127.0.0.1:{port}");
    let (st, body) = http(&addr, "GET", "/v1/models", "");
    assert_eq!(st, 200, "{body}");
    assert!(body.contains("llama3.2"), "{body}");
    let req = r#"{"model":"llama3.2","messages":[{"role":"user","content":"hi"}]}"#;
    let (st, body) = http(&addr, "POST", "/v1/chat/completions", req);
    assert_eq!(st, 200, "{body}");
    assert!(body.contains("from-ollama"), "{body}");
    handle.shutdown();
}

/// Connects to `to` from the given local port. The system may give two
/// connections the same local port when they go to different places, and
/// this makes it certain.
fn connect_from(local_port: u16, to: u16) -> TcpStream {
    use std::os::unix::io::FromRawFd;
    let addr = |port: u16| libc::sockaddr_in {
        sin_family: libc::AF_INET as libc::sa_family_t,
        sin_port: port.to_be(),
        sin_addr: libc::in_addr {
            s_addr: u32::from(std::net::Ipv4Addr::LOCALHOST).to_be(),
        },
        sin_zero: [0; 8],
    };
    let len = std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t;
    unsafe {
        let fd = libc::socket(libc::AF_INET, libc::SOCK_STREAM | libc::SOCK_CLOEXEC, 0);
        assert!(fd >= 0);
        let on: libc::c_int = 1;
        let on_len = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
        let on = (&on as *const libc::c_int).cast();
        libc::setsockopt(fd, libc::SOL_SOCKET, libc::SO_REUSEADDR, on, on_len);
        let from = addr(local_port);
        let rc = libc::bind(fd, (&from as *const libc::sockaddr_in).cast(), len);
        assert_eq!(rc, 0, "{}", std::io::Error::last_os_error());
        let to = addr(to);
        let rc = libc::connect(fd, (&to as *const libc::sockaddr_in).cast(), len);
        assert_eq!(rc, 0, "{}", std::io::Error::last_os_error());
        TcpStream::from_raw_fd(fd)
    }
}

/// Finishing one forwarded reply closes that client's connection. It used to
/// look for it by the client's address alone, and could close another
/// server's connection to a client on the same port number: that client then
/// got an empty reply. It failed these tests about once in a hundred runs.
#[test]
fn finishing_a_reply_closes_only_its_own_connection() {
    let reply = |text: &'static str| move |_: &str, _: &str| (200, "application/json", text.into());
    let (slow_basalt, quick_basalt) = (free_port(), free_port());
    spawn_basalt(slow_basalt, reply("slow"));
    spawn_basalt(quick_basalt, reply("quick"));
    let lock = |tag: &str| {
        std::env::temp_dir().join(format!("bloomery-pt-own-{tag}-{}", std::process::id()))
    };
    let held = bloomery_swap::lock::SwapLock::acquire(&lock("slow")).unwrap();
    let (slow_port, slow) = serve_fake_with_passthrough(cfg(slow_basalt, lock("slow")));
    let (quick_port, quick) = serve_fake_with_passthrough(cfg(quick_basalt, lock("quick")));

    let body = r#"{"model":"Qwen4-35B-A3B","messages":[]}"#;
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let from = free_port();
    let mut waiting = connect_from(from, slow_port);
    waiting.write_all(request.as_bytes()).unwrap();
    let mut other = connect_from(from, quick_port);
    other.write_all(request.as_bytes()).unwrap();
    let mut answer = String::new();
    other.read_to_string(&mut answer).unwrap();
    assert!(answer.ends_with("quick"), "{answer}");

    // The daemon closes the connection just after its last byte.
    thread::sleep(Duration::from_millis(100));
    drop(held);
    let mut answer = String::new();
    waiting.read_to_string(&mut answer).unwrap();
    assert!(answer.ends_with("slow"), "got {answer:?}");
    slow.shutdown();
    quick.shutdown();
}
