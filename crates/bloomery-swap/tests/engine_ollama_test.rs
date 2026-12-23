use bloomery_swap::config::EngineKind;
use bloomery_swap::host::Host;
use bloomery_swap::journal::{journal_path_for, read_journal, write_journal, RestoreJournal};
use bloomery_swap::live::LiveHost;
use bloomery_swap::recover::recover_abandoned;
use bloomery_swap::SwapConfig;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

fn tempfile_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "bloomery-swap-ollama-{}-{}-{}",
        tag,
        std::process::id(),
        free_port()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn ollama_cfg(dir: &Path, port: u16) -> SwapConfig {
    SwapConfig {
        engine: EngineKind::Ollama,
        ollama_port: port,
        ollama_model: "llama3.2".into(),
        lock_path: dir.join("swap.lock"),
        ready_wait_secs: 5,
        stop_wait_secs: 2,
        poll_ms: 50,
        ..SwapConfig::default()
    }
}

#[derive(Clone)]
struct FakeOllama {
    loaded: Arc<Mutex<Vec<String>>>,
    requests: Arc<Mutex<Vec<String>>>,
    alive: Arc<AtomicBool>,
}

impl FakeOllama {
    fn start(port: u16, initially_loaded: &[&str]) -> Self {
        let fake = Self {
            loaded: Arc::new(Mutex::new(
                initially_loaded.iter().map(|s| s.to_string()).collect(),
            )),
            requests: Arc::new(Mutex::new(Vec::new())),
            alive: Arc::new(AtomicBool::new(true)),
        };
        let state = fake.clone();
        thread::spawn(move || {
            let listener = TcpListener::bind(("127.0.0.1", port)).expect("bind fake ollama");
            listener.set_nonblocking(true).ok();
            while state.alive.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut stream, _)) => handle_ollama(&state, &mut stream),
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });
        wait_port(port, true);
        fake
    }

    fn loaded_models(&self) -> Vec<String> {
        self.loaded.lock().unwrap().clone()
    }

    fn requests(&self) -> Vec<String> {
        self.requests.lock().unwrap().clone()
    }
}

impl Drop for FakeOllama {
    fn drop(&mut self) {
        self.alive.store(false, Ordering::SeqCst);
    }
}

fn handle_ollama(state: &FakeOllama, stream: &mut TcpStream) {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 1024];
    stream.set_read_timeout(Some(Duration::from_secs(2))).ok();
    loop {
        let n = match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => n,
            Err(_) => break,
        };
        buf.extend_from_slice(&tmp[..n]);
        if buf.windows(4).any(|w| w == b"\r\n\r\n") {
            break;
        }
    }
    let req = String::from_utf8_lossy(&buf);
    let (head, rest) = req.split_once("\r\n\r\n").unwrap_or((req.as_ref(), ""));
    let mut lines = head.lines();
    let request_line = lines.next().unwrap_or("");
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("/");
    let mut content_length = 0usize;
    for line in lines {
        if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
            content_length = value.trim().parse().unwrap_or(0);
        }
    }
    let mut body = rest.as_bytes().to_vec();
    while body.len() < content_length {
        let n = match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => n,
            Err(_) => break,
        };
        body.extend_from_slice(&tmp[..n]);
    }
    let body = String::from_utf8_lossy(&body).to_string();
    state
        .requests
        .lock()
        .unwrap()
        .push(format!("{method} {path} {body}"));

    let (status, resp) = if method == "GET" && path == "/api/ps" {
        let models: Vec<String> = state
            .loaded
            .lock()
            .unwrap()
            .iter()
            .map(|name| format!(r#"{{"name":"{name}","model":"{name}"}}"#))
            .collect();
        (200, format!(r#"{{"models":[{}]}}"#, models.join(",")))
    } else if method == "POST" && path == "/api/generate" {
        let value: serde_json::Value = serde_json::from_str(&body).unwrap_or(serde_json::json!({}));
        let model = value
            .get("model")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let keep_alive_zero = match value.get("keep_alive") {
            Some(serde_json::Value::Number(n)) => n.as_i64() == Some(0) || n.as_u64() == Some(0),
            Some(serde_json::Value::String(s)) => s == "0" || s == "0s",
            _ => false,
        };
        let mut loaded = state.loaded.lock().unwrap();
        if keep_alive_zero {
            loaded.retain(|name| name != &model);
        } else if !model.is_empty() && !loaded.iter().any(|name| name == &model) {
            loaded.push(model);
        }
        (200, r#"{"done":true}"#.into())
    } else {
        (404, r#"{"error":"not found"}"#.into())
    };
    let resp_text = format!(
        "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
        resp.len()
    );
    let _ = stream.write_all(resp_text.as_bytes());
}

fn wait_port(port: u16, up: bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let open = TcpStream::connect(("127.0.0.1", port)).is_ok();
        if open == up {
            return;
        }
        if Instant::now() >= deadline {
            panic!(
                "port {port} did not become {}",
                if up { "open" } else { "closed" }
            );
        }
        thread::sleep(Duration::from_millis(50));
    }
}

#[test]
fn ollama_unload_frees_the_model_and_restore_loads_it_again() {
    let dir = tempfile_dir("unload");
    let port = free_port();
    let fake = FakeOllama::start(port, &["llama3.2"]);
    let cfg = ollama_cfg(&dir, port);
    let abort = Arc::new(AtomicBool::new(false));
    let mut host = LiveHost::new(cfg, abort);

    assert!(
        host.basalt_running().unwrap(),
        "a loaded Ollama model counts as the GPU occupant"
    );
    host.stop_basalt().expect("unload ollama model");
    assert!(
        TcpStream::connect(("127.0.0.1", port)).is_ok(),
        "Ollama server must stay up after unload"
    );
    assert!(
        fake.loaded_models().is_empty(),
        "model should be unloaded: {:?}",
        fake.loaded_models()
    );
    assert!(
        !host.basalt_running().unwrap(),
        "after unload the GPU occupant is gone even though Ollama still listens"
    );
    let unload = fake
        .requests()
        .into_iter()
        .find(|r| r.starts_with("POST /api/generate"))
        .expect("unload request");
    assert!(unload.contains("llama3.2"), "{unload}");
    assert!(
        unload.contains("\"keep_alive\":0") || unload.contains("\"keep_alive\": 0"),
        "unload must set keep_alive 0: {unload}"
    );

    host.start_basalt().expect("reload ollama model");
    assert_eq!(fake.loaded_models(), vec!["llama3.2".to_string()]);
    assert!(host.basalt_running().unwrap());
}

#[test]
fn ollama_without_a_loaded_model_is_not_treated_as_running() {
    let dir = tempfile_dir("idle");
    let port = free_port();
    let _fake = FakeOllama::start(port, &[]);
    let cfg = ollama_cfg(&dir, port);
    let abort = Arc::new(AtomicBool::new(false));
    let mut host = LiveHost::new(cfg, abort);
    assert!(
        !host.basalt_running().unwrap(),
        "idle Ollama with no loaded model must not look like a GPU occupant"
    );
}

#[test]
fn recover_reloads_the_ollama_model_from_the_restore_journal() {
    let dir = tempfile_dir("recover");
    let port = free_port();
    let fake = FakeOllama::start(port, &[]);
    let mut cfg = ollama_cfg(&dir, port);
    cfg.ollama_restore_models = vec!["llama3.2".into()];
    let journal = RestoreJournal::from_config(&cfg, true, false);
    write_journal(&journal_path_for(&cfg), &journal).unwrap();
    let stored = read_journal(&journal_path_for(&cfg))
        .unwrap()
        .expect("journal");
    assert_eq!(stored.engine, EngineKind::Ollama);
    assert_eq!(stored.ollama_restore_models, vec!["llama3.2".to_string()]);

    let restored = recover_abandoned(&cfg).expect("recover ollama");
    assert!(restored);
    assert_eq!(fake.loaded_models(), vec!["llama3.2".to_string()]);
    assert!(TcpStream::connect(("127.0.0.1", port)).is_ok());
}
