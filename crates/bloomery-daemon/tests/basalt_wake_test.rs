//! A Basalt that serves without its engine is told to load its model, by one
//! request at a time and never during a GPU swap. GPU-free.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use bloomery_daemon::swap_gate::SwapGateConfig;
use bloomery_swap::lock::SwapLock;

/// What a Basalt with no engine answers a load with.
#[derive(Clone, Copy, PartialEq)]
enum Load {
    Works,
    Fails,
}

struct Basalt {
    loaded: bool,
    loads: usize,
    load: Load,
}

/// A Basalt whose engine is dead. Each connection has a thread, so health
/// answers while the model loads.
fn basalt(load: Load) -> (String, Arc<Mutex<Basalt>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let state = Arc::new(Mutex::new(Basalt {
        loaded: false,
        loads: 0,
        load,
    }));
    let served = Arc::clone(&state);
    thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let state = Arc::clone(&served);
            thread::spawn(move || answer(stream, &state));
        }
    });
    (origin, state)
}

fn answer(mut stream: TcpStream, state: &Mutex<Basalt>) {
    let mut buf = [0u8; 4096];
    let n = stream.read(&mut buf).unwrap_or(0);
    let (status, body) = if buf[..n].starts_with(b"POST /v1/load ") {
        let load = {
            let mut st = state.lock().unwrap();
            st.loads += 1;
            st.load
        };
        thread::sleep(Duration::from_millis(300));
        if load == Load::Works {
            state.lock().unwrap().loaded = true;
            (200, r#"{"status":"loaded"}"#.to_string())
        } else {
            (503, r#"{"error":{"message":"the card is full"}}"#.into())
        }
    } else {
        let loaded = state.lock().unwrap().loaded;
        let health = serde_json::json!({"status": "ok", "loaded": loaded, "loading": false});
        (200, health.to_string())
    };
    let _ = write!(
        stream,
        "HTTP/1.1 {status} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
}

fn gate(origin: &str, name: &str) -> SwapGateConfig {
    let lock_path: PathBuf =
        std::env::temp_dir().join(format!("bloomery-wake-{name}-{}.lock", std::process::id()));
    let _ = std::fs::remove_file(&lock_path);
    SwapGateConfig {
        lock_path,
        hold_secs: 20,
        health_origin: Some(origin.to_string()),
        start_basalt: false,
    }
}

#[test]
fn many_waiters_ask_for_one_load() {
    let (origin, basalt) = basalt(Load::Works);
    let gate = gate(&origin, "one");
    thread::scope(|s| {
        let waiters: Vec<_> = (0..4)
            .map(|_| s.spawn(|| gate.wait_until_ready()))
            .collect();
        for waiter in waiters {
            waiter.join().unwrap().unwrap();
        }
    });
    assert_eq!(basalt.lock().unwrap().loads, 1);
}

#[test]
fn a_swap_keeps_basalt_unloaded() {
    let (origin, basalt) = basalt(Load::Works);
    let gate = gate(&origin, "swap");
    let swap = SwapLock::acquire(&gate.lock_path).unwrap();
    thread::scope(|s| {
        let waiter = s.spawn(|| gate.wait_until_ready());
        thread::sleep(Duration::from_millis(500));
        assert_eq!(basalt.lock().unwrap().loads, 0);
        drop(swap);
        waiter.join().unwrap().unwrap();
    });
    assert_eq!(basalt.lock().unwrap().loads, 1);
}

#[test]
fn a_load_that_fails_is_told_at_once() {
    let (origin, basalt) = basalt(Load::Fails);
    let started = Instant::now();
    let error = gate(&origin, "fails").wait_until_ready().unwrap_err();
    assert!(error.contains("the card is full"), "{error}");
    assert!(started.elapsed() < Duration::from_secs(5));
    assert_eq!(basalt.lock().unwrap().loads, 1);
}

#[test]
fn a_stopped_basalt_stays_stopped_unless_the_operator_said_otherwise() {
    let free = TcpListener::bind("127.0.0.1:0").unwrap();
    let origin = format!("http://{}", free.local_addr().unwrap());
    drop(free);
    let error = gate(&origin, "stopped").wait_until_ready().unwrap_err();
    assert!(error.contains("not reachable"), "{error}");
}
