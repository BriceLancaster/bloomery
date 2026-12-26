use crate::config::SwapConfig;
use crate::live::{install_abort_handler, LiveHost};
use crate::lock::SwapLock;
use crate::recover::{recover_abandoned, recover_abandoned_locked};
use crate::swap::run_swap;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

pub fn serve_stdio(cfg: SwapConfig) -> i32 {
    if let Err(err) = recover_abandoned(&cfg) {
        eprintln!("bloomery-swap: leftover restore failed: {err}");
    }
    let process_abort = Arc::new(AtomicBool::new(false));
    install_abort_handler(Arc::clone(&process_abort));

    let (tx, rx) = std::sync::mpsc::channel::<String>();
    thread::spawn(move || {
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            let Ok(line) = line else {
                break;
            };
            if tx.send(line).is_err() {
                break;
            }
        }
    });

    let stdout = Arc::new(Mutex::new(std::io::stdout()));
    let inflight: Arc<Mutex<HashMap<String, Arc<AtomicBool>>>> =
        Arc::new(Mutex::new(HashMap::new()));
    let workers: Arc<Mutex<Vec<thread::JoinHandle<()>>>> = Arc::new(Mutex::new(Vec::new()));

    loop {
        let line = match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(line) => line,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        };
        if line.trim().is_empty() {
            continue;
        }
        let request: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let method = request.get("method").and_then(Value::as_str).unwrap_or("");
        if method == "notifications/initialized" {
            continue;
        }
        if method == "notifications/cancelled" {
            if let Some(id) = request.pointer("/params/requestId") {
                let key = request_id_key(id);
                if let Some(flag) = inflight.lock().ok().and_then(|map| map.get(&key).cloned()) {
                    flag.store(true, Ordering::SeqCst);
                }
            }
            continue;
        }
        let id = request.get("id").cloned().unwrap_or(Value::Null);
        if method == "tools/call" {
            let abort = Arc::new(AtomicBool::new(false));
            if process_abort.load(Ordering::SeqCst) {
                abort.store(true, Ordering::SeqCst);
            }
            let key = request_id_key(&id);
            if let Ok(mut map) = inflight.lock() {
                map.insert(key.clone(), Arc::clone(&abort));
            }
            let cfg = cfg.clone();
            let stdout = Arc::clone(&stdout);
            let inflight = Arc::clone(&inflight);
            let process_abort = Arc::clone(&process_abort);
            let handle = thread::spawn(move || {
                let result = match call_tool(
                    &cfg,
                    request.get("params"),
                    Arc::clone(&abort),
                    process_abort,
                ) {
                    Ok(value) => value,
                    Err(err) => json!({
                        "content": [{ "type": "text", "text": err }],
                        "isError": true
                    }),
                };
                let cancelled = abort.load(Ordering::SeqCst);
                if let Ok(mut map) = inflight.lock() {
                    map.remove(&key);
                }
                if cancelled {
                    return;
                }
                let response = json!({ "jsonrpc": "2.0", "id": id, "result": result });
                if let Ok(mut out) = stdout.lock() {
                    let _ = writeln!(out, "{response}");
                    let _ = out.flush();
                }
            });
            if let Ok(mut list) = workers.lock() {
                list.retain(|h| !h.is_finished());
                list.push(handle);
            }
            continue;
        }
        let result = match method {
            "initialize" => json!({
                "protocolVersion": "2024-11-05",
                "capabilities": { "tools": {} },
                "serverInfo": { "name": "bloomery-swap", "version": "0.1.0" }
            }),
            "tools/list" => json!({
                "tools": [{
                    "name": "generate_image",
                    "description": "Swap the GPU from Basalt, llama.cpp, or Ollama to ComfyUI, generate one or more images, then restore that engine.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "prompt": { "type": "string" },
                            "prompts": { "type": "array", "items": { "type": "string" } }
                        }
                    }
                }]
            }),
            "ping" => json!({}),
            _ => {
                let response = json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": { "code": -32601, "message": format!("unknown method {method}") }
                });
                if let Ok(mut out) = stdout.lock() {
                    let _ = writeln!(out, "{response}");
                    let _ = out.flush();
                }
                continue;
            }
        };
        let response = json!({ "jsonrpc": "2.0", "id": id, "result": result });
        if let Ok(mut out) = stdout.lock() {
            if writeln!(out, "{response}").is_err() {
                break;
            }
            let _ = out.flush();
        }
    }
    if let Ok(mut list) = workers.lock() {
        for handle in list.drain(..) {
            let _ = handle.join();
        }
    }
    0
}

fn request_id_key(id: &Value) -> String {
    match id {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        other => other.to_string(),
    }
}

fn call_tool(
    cfg: &SwapConfig,
    params: Option<&Value>,
    abort: Arc<AtomicBool>,
    process_abort: Arc<AtomicBool>,
) -> Result<Value, String> {
    let params = params.ok_or_else(|| "missing params".to_string())?;
    let name = params.get("name").and_then(Value::as_str).unwrap_or("");
    if name != "generate_image" {
        return Err(format!("unknown tool {name}"));
    }
    let args = params.get("arguments").cloned().unwrap_or(json!({}));
    let mut prompts = Vec::new();
    if let Some(prompt) = args.get("prompt").and_then(Value::as_str) {
        prompts.push(prompt.to_string());
    }
    if let Some(list) = args.get("prompts").and_then(Value::as_array) {
        for item in list {
            if let Some(prompt) = item.as_str() {
                prompts.push(prompt.to_string());
            }
        }
    }
    if prompts.is_empty() {
        return Err("generate_image requires prompt or prompts".into());
    }
    if process_abort.load(Ordering::SeqCst) {
        abort.store(true, Ordering::SeqCst);
    }
    let combined = Arc::new(AtomicBool::new(abort.load(Ordering::SeqCst)));
    let watch_abort = Arc::clone(&abort);
    let watch_process = Arc::clone(&process_abort);
    let watch_combined = Arc::clone(&combined);
    let stop_watch = Arc::new(AtomicBool::new(false));
    let stop_flag = Arc::clone(&stop_watch);
    let watcher = thread::spawn(move || {
        while !stop_flag.load(Ordering::SeqCst) {
            if watch_abort.load(Ordering::SeqCst) || watch_process.load(Ordering::SeqCst) {
                watch_combined.store(true, Ordering::SeqCst);
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }
    });
    let _lock = SwapLock::acquire(&cfg.lock_path).map_err(|e| e.to_string())?;
    recover_abandoned_locked(cfg).map_err(|e| e.to_string())?;
    let mut host = LiveHost::new(cfg.clone(), combined);
    let outcome = run_swap(&mut host, &prompts, &cfg.policy());
    stop_watch.store(true, Ordering::SeqCst);
    let _ = watcher.join();
    match outcome {
        Ok(outcome) => Ok(success_result(
            &outcome.images,
            outcome.agent_note.as_deref(),
        )),
        Err(err) => Ok(error_result(&err)),
    }
}

fn image_strings(images: &[std::path::PathBuf]) -> Vec<String> {
    images.iter().map(|p| p.display().to_string()).collect()
}

/// The images, plus what a caller cannot see otherwise: an agent that will
/// have forgotten everything after this swap.
fn success_result(images: &[std::path::PathBuf], agent_note: Option<&str>) -> Value {
    let mut answer = json!({ "images": image_strings(images) });
    if let Some(note) = agent_note {
        answer["agent_note"] = json!(note);
    }
    json!({
        "content": [{
            "type": "text",
            "text": serde_json::to_string(&answer).unwrap_or_default()
        }]
    })
}

/// MCP tool errors stay errors, and a ComfyUI conflict still carries any
/// image paths that generation already wrote.
pub fn error_result(err: &crate::error::SwapError) -> Value {
    let text = match err {
        crate::error::SwapError::ComfyConflict { images } if !images.is_empty() => {
            serde_json::to_string(&json!({
                "error": err.to_string(),
                "images": image_strings(images),
            }))
            .unwrap_or_else(|_| err.to_string())
        }
        _ => err.to_string(),
    };
    json!({
        "content": [{ "type": "text", "text": text }],
        "isError": true
    })
}
