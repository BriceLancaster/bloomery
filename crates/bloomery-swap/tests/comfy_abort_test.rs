//! Cancel during ComfyUI generation polling must stop the wait and interrupt
//! the in-flight prompt.

use bloomery_swap::comfy;
use bloomery_swap::config::SwapConfig;
use bloomery_swap::error::SwapError;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

fn read_http_request(stream: &mut TcpStream) -> Option<(String, String, String)> {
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
    let header_end = buf.windows(4).position(|w| w == b"\r\n\r\n")? + 4;
    let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let content_length = head
        .lines()
        .find_map(|line| {
            let lower = line.to_ascii_lowercase();
            lower
                .strip_prefix("content-length:")
                .and_then(|v| v.trim().parse::<usize>().ok())
        })
        .unwrap_or(0);
    while buf.len() < header_end + content_length {
        let n = stream.read(&mut tmp).ok()?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
    }
    let body = String::from_utf8_lossy(&buf[header_end..]).to_string();
    let mut parts = head.lines().next().unwrap_or("").split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("/").to_string();
    Some((method, path, body))
}

fn write_json(stream: &mut TcpStream, status: u16, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
}

fn cfg(comfy_port: u16) -> SwapConfig {
    SwapConfig {
        comfy_host: "127.0.0.1".into(),
        comfy_port,
        comfy_workflow: PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/qwen-image-2.1-turbo.json"),
        generate_wait_secs: 8,
        poll_ms: 50,
        ..SwapConfig::default()
    }
}

#[test]
fn generate_image_honors_abort_during_history_polling() {
    let port = free_port();
    let interrupted = Arc::new(AtomicBool::new(false));
    let interrupted_flag = Arc::clone(&interrupted);
    let prompt_seen = Arc::new(AtomicBool::new(false));
    let prompt_flag = Arc::clone(&prompt_seen);
    thread::spawn(move || {
        let listener = TcpListener::bind(("127.0.0.1", port)).expect("bind fake comfy");
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let Some((method, path, _body)) = read_http_request(&mut stream) else {
                continue;
            };
            if method == "POST" && path == "/prompt" {
                prompt_flag.store(true, Ordering::SeqCst);
                write_json(&mut stream, 200, r#"{"prompt_id":"p1","node_errors":{}}"#);
            } else if method == "GET" && path.starts_with("/history/") {
                write_json(&mut stream, 200, r#"{}"#);
            } else if method == "POST" && path == "/interrupt" {
                interrupted_flag.store(true, Ordering::SeqCst);
                write_json(&mut stream, 200, r#"{}"#);
            } else if method == "GET" && path == "/system_stats" {
                write_json(&mut stream, 200, r#"{"system":{}}"#);
            } else {
                write_json(&mut stream, 404, r#"{"error":"not_found"}"#);
            }
        }
    });
    thread::sleep(Duration::from_millis(50));

    let abort = Arc::new(AtomicBool::new(false));
    let abort_flag = Arc::clone(&abort);
    thread::spawn(move || {
        let start = Instant::now();
        while !prompt_seen.load(Ordering::SeqCst) && start.elapsed() < Duration::from_secs(3) {
            thread::sleep(Duration::from_millis(20));
        }
        thread::sleep(Duration::from_millis(80));
        abort_flag.store(true, Ordering::SeqCst);
    });

    let start = Instant::now();
    let err = comfy::generate_image(&cfg(port), "a red bicycle", abort.as_ref())
        .expect_err("abort during generation");
    match err {
        SwapError::Interrupted => {}
        other => panic!("expected interrupt, got {other}"),
    }
    assert!(
        start.elapsed() < Duration::from_secs(3),
        "generation polling ignored abort for {:?}",
        start.elapsed()
    );
    let deadline = Instant::now() + Duration::from_secs(2);
    while !interrupted.load(Ordering::SeqCst) && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(20));
    }
    assert!(
        interrupted.load(Ordering::SeqCst),
        "cancel must POST /interrupt so ComfyUI stops the in-flight prompt"
    );
}
