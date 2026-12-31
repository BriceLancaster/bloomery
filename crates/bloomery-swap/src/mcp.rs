use crate::config::{Media, SwapConfig};
use crate::live::{install_abort_handler, LiveHost};
use crate::lock::SwapLock;
use crate::recover::{recover_abandoned, recover_abandoned_locked};
use crate::swap::run_swap;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::PathBuf;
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
            "tools/list" => json!({ "tools": tools(&cfg) }),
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

/// `generate_video` is offered only when swap.toml names a workflow for it.
fn tools(cfg: &SwapConfig) -> Vec<Value> {
    let mut tools = vec![json!({
        "name": "generate_image",
        "description": "Swap the GPU from Basalt, llama.cpp, or Ollama to ComfyUI, generate one or more images, then restore that engine.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": { "type": "string" },
                "prompts": { "type": "array", "items": { "type": "string" } }
            }
        }
    })];
    let video = &cfg.video;
    let (from_text, from_picture) = (video.text.is_some(), video.picture.is_some());
    let longer = video.extend.is_some();
    if from_text || from_picture || longer {
        let mut properties = json!({
            "prompt": {
                "type": "string",
                "description": "What happens in the video, how the camera moves, and what is heard."
            }
        });
        let mut required = vec!["prompt"];
        if from_picture {
            properties["image"] = json!({
                "type": "string",
                "description": "Full path of a PNG, JPEG or WebP picture that the video starts from."
            });
            if !from_text && !longer {
                required.push("image");
            }
        }
        if longer {
            properties["extend"] = json!({
                "type": "string",
                "description": "Full path of an MP4 video to make about 5 seconds longer, such as one that this tool made. The prompt then says only what happens and is heard next. The result is a new file with the whole video, and can be extended again. Not together with image."
            });
            if !from_text && !from_picture {
                required.push("extend");
            }
        }
        let what = if longer {
            "generate one short video or make a finished one longer"
        } else {
            "generate one short video"
        };
        tools.push(json!({
            "name": "generate_video",
            "description": format!("Swap the GPU from Basalt, llama.cpp, or Ollama to ComfyUI, {what}, then restore that engine. Takes minutes, and no model answers meanwhile. Returns the path of the video file."),
            "inputSchema": {
                "type": "object",
                "properties": properties,
                "required": required
            }
        }));
    }
    tools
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
    let args = params.get("arguments").cloned().unwrap_or(json!({}));
    let (cfg, prompts) = match name {
        "generate_image" => (cfg.clone(), image_prompts(&args)?),
        "generate_video" => {
            let prompt = args
                .get("prompt")
                .and_then(Value::as_str)
                .ok_or("generate_video requires prompt")?;
            let cfg = match (
                path_argument(&args, "image")?,
                path_argument(&args, "extend")?,
            ) {
                (Some(_), Some(_)) => {
                    return Err("image and extend can't be used together".into());
                }
                (None, Some(video)) => cfg.for_longer_video(&video),
                (image, None) => cfg.for_video(image.as_deref()),
            }
            .map_err(|e| e.to_string())?;
            (cfg, vec![prompt.to_string()])
        }
        _ => return Err(format!("unknown tool {name}")),
    };
    let cfg = &cfg;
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
            cfg.media,
            &outcome.images,
            outcome.agent_note.as_deref(),
        )),
        Err(err) => Ok(error_result(cfg.media, &err)),
    }
}

/// An optional path. A model may leave it out, or send null or nothing in it.
fn path_argument(args: &Value, name: &str) -> Result<Option<PathBuf>, String> {
    match args.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(path)) if path.is_empty() => Ok(None),
        Some(Value::String(path)) => Ok(Some(PathBuf::from(path))),
        Some(_) => Err(format!("{name} must be the full path of a file")),
    }
}

fn image_prompts(args: &Value) -> Result<Vec<String>, String> {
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
    Ok(prompts)
}

fn image_strings(images: &[PathBuf]) -> Vec<String> {
    images.iter().map(|p| p.display().to_string()).collect()
}

/// The files, plus what a caller cannot see otherwise: an agent that will
/// have forgotten everything after this swap.
fn success_result(media: Media, images: &[PathBuf], agent_note: Option<&str>) -> Value {
    let mut answer = json!({ media.output_key(): image_strings(images) });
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
/// paths that generation already wrote.
pub fn error_result(media: Media, err: &crate::error::SwapError) -> Value {
    let text = match err {
        crate::error::SwapError::ComfyConflict { images } if !images.is_empty() => {
            serde_json::to_string(&json!({
                "error": err.to_string(),
                media.output_key(): image_strings(images),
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
