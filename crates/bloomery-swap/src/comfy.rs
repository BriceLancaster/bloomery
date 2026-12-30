use crate::config::{Media, SwapConfig};
use crate::error::SwapError;
use crate::http;
use crate::video::{self, InputCopy};
use crate::workflow::{prepare_api_prompt, set_seeds, set_source};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// How long a listening ComfyUI may fail to answer before its work is given
/// up. Loading a large model can keep its web server from answering.
const SILENCE_LIMIT: Duration = Duration::from_secs(60);

/// Run the configured workflow once with `prompt` and return the file it made.
pub fn generate(cfg: &SwapConfig, prompt: &str, abort: &AtomicBool) -> Result<PathBuf, SwapError> {
    if abort.load(Ordering::SeqCst) {
        return Err(SwapError::Interrupted);
    }
    let mut api = prepare_api_prompt(&cfg.read_workflow()?, prompt, cfg.prompt_node_id)?;
    if cfg.media == Media::Video {
        set_seeds(&mut api, video::fresh_seed());
    }
    // Lives until the workflow has ended, however it ends.
    let mut _input = None;
    if let Some(source) = &cfg.source {
        let copy = InputCopy::new(&cfg.comfy_dir, source)?;
        set_source(&mut api, source.kind, &copy.name, source.node_id)?;
        _input = Some(copy);
    }
    let prompt_id = submit(cfg, &api)?;
    let result = wait_for_file(cfg, &prompt_id, abort);
    if result.is_err() {
        // A ComfyUI that the swap did not start is not stopped afterwards,
        // so work that nobody waits for would keep the card.
        interrupt_generation(cfg, &prompt_id);
    }
    result
}

fn submit(cfg: &SwapConfig, api: &Value) -> Result<String, SwapError> {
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
    Ok(submitted_json
        .get("prompt_id")
        .and_then(Value::as_str)
        .ok_or_else(|| SwapError::Generate("ComfyUI /prompt missing prompt_id".into()))?
        .to_string())
}

fn wait_for_file(
    cfg: &SwapConfig,
    prompt_id: &str,
    abort: &AtomicBool,
) -> Result<PathBuf, SwapError> {
    let deadline = Instant::now() + Duration::from_secs(cfg.generate_wait_secs);
    let mut last_answer = Instant::now();
    loop {
        if abort.load(Ordering::SeqCst) {
            return Err(SwapError::Interrupted);
        }
        let history = http::request(
            &cfg.comfy_host,
            cfg.comfy_port,
            "GET",
            &format!("/history/{prompt_id}"),
            None,
            Duration::from_secs(15),
        );
        match history {
            Ok(history) => {
                last_answer = Instant::now();
                if history.status == 200 {
                    let value: Value = serde_json::from_str(&history.body)
                        .map_err(|e| SwapError::Generate(format!("ComfyUI history JSON: {e}")))?;
                    if let Some(entry) = value.get(prompt_id) {
                        if let Some(path) = finished_file(cfg, entry)? {
                            return Ok(path);
                        }
                    }
                }
            }
            Err(err) => {
                let gone = !http::port_open(&cfg.comfy_host, cfg.comfy_port);
                if gone || last_answer.elapsed() >= SILENCE_LIMIT {
                    return Err(err);
                }
            }
        }
        if Instant::now() >= deadline {
            return Err(SwapError::Generate(
                "timed out waiting for ComfyUI generation".into(),
            ));
        }
        sleep_unless_aborted(cfg.poll_ms.max(50), abort)?;
    }
}

/// The file a finished prompt made. `None` while it has none to show and has
/// not said that it ended.
fn finished_file(cfg: &SwapConfig, entry: &Value) -> Result<Option<PathBuf>, SwapError> {
    let found = match cfg.media {
        Media::Picture => image_path_from_history(cfg, entry)?,
        Media::Video => video_path_from_history(cfg, entry),
    };
    if found.is_some() {
        return Ok(found);
    }
    match entry.pointer("/status/status_str").and_then(Value::as_str) {
        Some("error") => Err(SwapError::Generate(format!(
            "ComfyUI generation failed: {entry}"
        ))),
        Some("success") => Err(SwapError::Generate(format!(
            "the workflow {} finished without saving a file",
            cfg.comfy_workflow.display()
        ))),
        _ => Ok(None),
    }
}

/// Stop this prompt and no other: a ComfyUI that the user opened may be
/// working on something else, with this one still waiting in its queue.
fn interrupt_generation(cfg: &SwapConfig, prompt_id: &str) {
    for (path, body) in [
        ("/queue", json!({ "delete": [prompt_id] })),
        ("/interrupt", json!({ "prompt_id": prompt_id })),
    ] {
        let _ = http::request(
            &cfg.comfy_host,
            cfg.comfy_port,
            "POST",
            path,
            Some(&body.to_string()),
            Duration::from_secs(5),
        );
    }
}

fn sleep_unless_aborted(ms: u64, abort: &AtomicBool) -> Result<(), SwapError> {
    let deadline = Instant::now() + Duration::from_millis(ms);
    while Instant::now() < deadline {
        if abort.load(Ordering::SeqCst) {
            return Err(SwapError::Interrupted);
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        std::thread::sleep(remaining.min(Duration::from_millis(25)));
    }
    Ok(())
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

/// The first saved video, whichever list its node reports it in: ComfyUI's
/// SaveVideo uses `images`, VideoHelperSuite uses `gifs`. Previews are in
/// ComfyUI's temp folder, which it empties when it stops, so they do not count.
fn video_path_from_history(cfg: &SwapConfig, entry: &Value) -> Option<PathBuf> {
    let outputs = entry.get("outputs").and_then(Value::as_object)?;
    outputs
        .values()
        .filter_map(Value::as_object)
        .flat_map(|output| output.values())
        .filter_map(Value::as_array)
        .flatten()
        .find_map(|file| {
            let filename = file.get("filename").and_then(Value::as_str)?;
            let kind = file.get("type").and_then(Value::as_str);
            if !video::is_video(filename) || !matches!(kind, None | Some("output")) {
                return None;
            }
            let subfolder = file.get("subfolder").and_then(Value::as_str).unwrap_or("");
            Some(cfg.comfy_output_dir.join(subfolder).join(filename))
        })
}

pub fn wait_ready(cfg: &SwapConfig, abort: &AtomicBool) -> Result<(), SwapError> {
    let deadline = Instant::now() + Duration::from_secs(cfg.ready_wait_secs);
    loop {
        if abort.load(Ordering::SeqCst) {
            return Err(SwapError::Interrupted);
        }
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
        sleep_unless_aborted(cfg.poll_ms.max(50), abort)?;
    }
}
