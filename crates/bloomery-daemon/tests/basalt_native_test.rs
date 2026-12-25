//! Native Basalt substrate through the pager, GPU-free, against a fake server.
#![cfg(feature = "basalt")]

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use bloomery_core::gguf::parse_model_meta;
use bloomery_core::journal::{replay, Event, PagerOpKind};
use bloomery_daemon::agents::ImageStore;
use bloomery_daemon::pager::Pager;
use bloomery_substrate::basalt::{BasaltConfig, BasaltSubstrate};

#[derive(Default)]
struct FakeState {
    next_session: u64,
    sessions: HashMap<String, Vec<u8>>,
    overflow_infer: bool,
    reject_restore: bool,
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
            if st.overflow_infer {
                return (413, b"prompt would exceed the window".to_vec());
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
                    None => (404, b"missing".to_vec()),
                };
            }
            if method == "PUT" {
                if st.reject_restore || body == b"bad-image" {
                    return (409, b"state size mismatch".to_vec());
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

#[test]
fn pager_suspend_resume_and_measured_geometry() {
    let dir = std::env::temp_dir().join("bloomery-basalt-native-pager");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let pack = write_pack(&dir);
    let meta = parse_model_meta(&pack).unwrap();
    let (port, _) = start_fake();
    let mut substrate = BasaltSubstrate::new(BasaltConfig {
        base_url: Some(format!("http://127.0.0.1:{port}")),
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

    let agent = pager.create_agent("qwen4", 100, Some(128), 1000).unwrap();
    pager.infer(&agent.id, "hello", 8, None).unwrap();
    pager.suspend(&agent.id).unwrap();
    pager.infer(&agent.id, "again", 8, None).unwrap();

    let events = replay(&dir.join("j.jsonl")).unwrap();
    assert!(events.iter().any(|e| matches!(
        e,
        Event::PagerOp {
            op: PagerOpKind::SuspendSave,
            ..
        }
    )));
    assert!(events.iter().any(|e| matches!(
        e,
        Event::PagerOp {
            op: PagerOpKind::ResumeLoad,
            ..
        }
    )));
}

#[test]
fn pager_window_refusal_from_native_infer() {
    let dir = std::env::temp_dir().join("bloomery-basalt-native-window");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let pack = write_pack(&dir);
    let meta = parse_model_meta(&pack).unwrap();
    let (port, state) = start_fake();
    state.lock().unwrap().overflow_infer = true;
    let substrate = BasaltSubstrate::new(BasaltConfig {
        base_url: Some(format!("http://127.0.0.1:{port}")),
        ready_wait: Duration::from_secs(2),
        model: "qwen4".into(),
        ..BasaltConfig::default()
    });
    let journal = bloomery_core::journal::Journal::open(&dir.join("j.jsonl")).unwrap();
    let images = ImageStore::new(&dir.join("images")).unwrap();
    let mut pager = Pager::new(substrate, journal, images, Box::new(|| Some(1 << 30)));
    pager.register_model("qwen4", &pack, meta, None).unwrap();
    pager.apply_measured_geometry("qwen4", 20480, 1024).unwrap();
    pager.set_allow_unprofiled(true);
    let agent = pager.create_agent("qwen4", 100, Some(128), 1000).unwrap();
    let err = pager.infer(&agent.id, "hello", 8, None).unwrap_err();
    let msg = format!("{err:?}");
    assert!(
        msg.contains("PromptTooLarge") || msg.contains("exceed the window"),
        "{msg}"
    );
}

#[test]
fn pager_size_mismatch_cold_starts() {
    let dir = std::env::temp_dir().join("bloomery-basalt-native-mismatch");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let pack = write_pack(&dir);
    let meta = parse_model_meta(&pack).unwrap();
    let (port, state) = start_fake();
    let substrate = BasaltSubstrate::new(BasaltConfig {
        base_url: Some(format!("http://127.0.0.1:{port}")),
        ready_wait: Duration::from_secs(2),
        model: "qwen4".into(),
        ..BasaltConfig::default()
    });
    let journal = bloomery_core::journal::Journal::open(&dir.join("j.jsonl")).unwrap();
    let images = ImageStore::new(&dir.join("images")).unwrap();
    let mut pager = Pager::new(substrate, journal, images, Box::new(|| Some(1 << 30)));
    pager.register_model("qwen4", &pack, meta, None).unwrap();
    pager.apply_measured_geometry("qwen4", 20480, 1024).unwrap();
    pager.set_allow_unprofiled(true);
    let agent = pager.create_agent("qwen4", 100, Some(128), 1000).unwrap();
    pager.infer(&agent.id, "hello", 8, None).unwrap();
    pager.suspend(&agent.id).unwrap();
    state.lock().unwrap().reject_restore = true;
    pager.infer(&agent.id, "again", 8, None).unwrap();
    let events = replay(&dir.join("j.jsonl")).unwrap();
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::Degraded { reason } if reason.contains("invalidated"))),
        "{events:?}"
    );
}
