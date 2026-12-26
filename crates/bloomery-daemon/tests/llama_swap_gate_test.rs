//! The GPU-swap gate without a Basalt origin, which is how the llama.cpp
//! daemon runs it: requests that touch the GPU wait for the swap lock.

mod common;

use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use bloomery_daemon::http::{serve_shared_with_swap_gate, ServerHandle};
use bloomery_daemon::swap_gate::SwapGateConfig;
use common::pager::{fresh_dir, meta, pager_in, write_gguf};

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
        "{method} {path} HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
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
