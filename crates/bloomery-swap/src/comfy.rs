use crate::config::SwapConfig;
use crate::error::SwapError;
use crate::http;
use crate::workflow::prepare_api_prompt;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub fn generate_image(cfg: &SwapConfig, prompt: &str) -> Result<PathBuf, SwapError> {
    let workflow = std::fs::read_to_string(&cfg.comfy_workflow).map_err(|e| {
        SwapError::Workflow(format!(
            "could not read workflow {}: {e}",
            cfg.comfy_workflow.display()
        ))
    })?;
    let api = prepare_api_prompt(&workflow, prompt, cfg.prompt_node_id)?;
    let client_id = format!(
        "bloomery-swap-{}",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0)
    );
    let payload = json!({ "prompt": api, "client_id": client_id }).to_string();
    let submitted = http::request(
        &cfg.comfy_host,
        cfg.comfy_port,
        "POST",
        "/prompt",
        Some(&payload),
        Duration::from_secs(30),
    )?;
    if submitted.status != 200 {
        return Err(SwapError::Generate(format!(
            "ComfyUI /prompt returned {}: {}",
            submitted.status, submitted.body
        )));
    }
    let submitted_json: Value = serde_json::from_str(&submitted.body)
        .map_err(|e| SwapError::Generate(format!("ComfyUI /prompt JSON: {e}")))?;
    if let Some(errors) = submitted_json.get("node_errors") {
        if errors.as_object().map(|m| !m.is_empty()).unwrap_or(false) {
            return Err(SwapError::Generate(format!(
                "ComfyUI node errors: {errors}"
            )));
        }
    }
    let prompt_id = submitted_json
        .get("prompt_id")
        .and_then(Value::as_str)
        .ok_or_else(|| SwapError::Generate("ComfyUI /prompt missing prompt_id".into()))?
        .to_string();

    let deadline = Instant::now() + Duration::from_secs(cfg.generate_wait_secs);
    loop {
        let history = http::request(
            &cfg.comfy_host,
            cfg.comfy_port,
            "GET",
            &format!("/history/{prompt_id}"),
            None,
            Duration::from_secs(15),
        )?;
        if history.status == 200 {
            let value: Value = serde_json::from_str(&history.body)
                .map_err(|e| SwapError::Generate(format!("ComfyUI history JSON: {e}")))?;
            if let Some(entry) = value.get(&prompt_id) {
                if let Some(path) = image_path_from_history(cfg, entry)? {
                    return Ok(path);
                }
                if entry.pointer("/status/status_str").and_then(Value::as_str) == Some("error") {
                    return Err(SwapError::Generate(format!(
                        "ComfyUI generation failed: {entry}"
                    )));
                }
            }
        }
        if Instant::now() >= deadline {
            return Err(SwapError::Generate(
                "timed out waiting for ComfyUI generation".into(),
            ));
        }
        std::thread::sleep(Duration::from_millis(cfg.poll_ms.max(50)));
    }
}

fn image_path_from_history(cfg: &SwapConfig, entry: &Value) -> Result<Option<PathBuf>, SwapError> {
    let Some(outputs) = entry.get("outputs").and_then(Value::as_object) else {
        return Ok(None);
    };
    for output in outputs.values() {
        let Some(images) = output.get("images").and_then(Value::as_array) else {
            continue;
        };
        if let Some(image) = images.first() {
            let filename = image
                .get("filename")
                .and_then(Value::as_str)
                .ok_or_else(|| SwapError::Generate("ComfyUI image missing filename".into()))?;
            let subfolder = image.get("subfolder").and_then(Value::as_str).unwrap_or("");
            let mut path = cfg.comfy_output_dir.clone();
            if !subfolder.is_empty() {
                path.push(subfolder);
            }
            path.push(filename);
            return Ok(Some(path));
        }
    }
    Ok(None)
}

pub fn wait_ready(cfg: &SwapConfig) -> Result<(), SwapError> {
    let deadline = Instant::now() + Duration::from_secs(cfg.ready_wait_secs);
    loop {
        if http::port_open(&cfg.comfy_host, cfg.comfy_port) {
            if let Ok(resp) = http::request(
                &cfg.comfy_host,
                cfg.comfy_port,
                "GET",
                "/system_stats",
                None,
                Duration::from_secs(2),
            ) {
                if resp.status == 200 {
                    return Ok(());
                }
            }
        }
        if Instant::now() >= deadline {
            return Err(SwapError::Host(
                "ComfyUI did not become ready before timeout".into(),
            ));
        }
        std::thread::sleep(Duration::from_millis(cfg.poll_ms.max(50)));
    }
}
