use crate::config::SwapConfig;
use crate::live::{install_abort_handler, LiveHost};
use crate::lock::SwapLock;
use crate::recover::{recover_abandoned, recover_abandoned_locked};
use crate::swap::run_swap;
use serde_json::{json, Value};
use std::io::{BufRead, Write};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

pub fn serve_stdio(cfg: SwapConfig) -> i32 {
    if let Err(err) = recover_abandoned(&cfg) {
        eprintln!("bloomery-swap: leftover restore failed: {err}");
    }
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    for line in stdin.lock().lines() {
        let Ok(line) = line else {
            break;
        };
        if line.trim().is_empty() {
            continue;
        }
        let request: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(_) => continue,
        };
        if request.get("method").and_then(Value::as_str) == Some("notifications/initialized") {
            continue;
        }
        let id = request.get("id").cloned().unwrap_or(Value::Null);
        let method = request.get("method").and_then(Value::as_str).unwrap_or("");
        let result = match method {
            "initialize" => json!({
                "protocolVersion": "2024-11-05",
                "capabilities": { "tools": {} },
                "serverInfo": { "name": "bloomery-swap", "version": "0.1.0" }
            }),
            "tools/list" => json!({
                "tools": [{
                    "name": "generate_image",
                    "description": "Swap the GPU from Basalt to ComfyUI, generate one or more images, then restore Basalt.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "prompt": { "type": "string" },
                            "prompts": { "type": "array", "items": { "type": "string" } }
                        }
                    }
                }]
            }),
            "tools/call" => match call_tool(&cfg, request.get("params")) {
                Ok(value) => value,
                Err(err) => json!({
                    "content": [{ "type": "text", "text": err }],
                    "isError": true
                }),
            },
            "ping" => json!({}),
            _ => {
                let response = json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": { "code": -32601, "message": format!("unknown method {method}") }
                });
                let _ = writeln!(stdout, "{response}");
                let _ = stdout.flush();
                continue;
            }
        };
        let response = json!({ "jsonrpc": "2.0", "id": id, "result": result });
        if writeln!(stdout, "{response}").is_err() {
            break;
        }
        let _ = stdout.flush();
    }
    0
}

fn call_tool(cfg: &SwapConfig, params: Option<&Value>) -> Result<Value, String> {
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
    let abort = Arc::new(AtomicBool::new(false));
    install_abort_handler(Arc::clone(&abort));
    let _lock = SwapLock::acquire(&cfg.lock_path).map_err(|e| e.to_string())?;
    recover_abandoned_locked(cfg).map_err(|e| e.to_string())?;
    let mut host = LiveHost::new(cfg.clone(), abort);
    match run_swap(&mut host, &prompts, &cfg.policy()) {
        Ok(outcome) => Ok(success_result(&outcome.images)),
        Err(err) => Ok(error_result(&err)),
    }
}

fn image_strings(images: &[std::path::PathBuf]) -> Vec<String> {
    images.iter().map(|p| p.display().to_string()).collect()
}

fn success_result(images: &[std::path::PathBuf]) -> Value {
    json!({
        "content": [{
            "type": "text",
            "text": serde_json::to_string(&json!({ "images": image_strings(images) })).unwrap_or_default()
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
