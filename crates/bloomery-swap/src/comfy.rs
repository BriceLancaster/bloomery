use crate::config::{Media, SoundNodes, SwapConfig};
use crate::error::SwapError;
use crate::http;
use crate::loudness;
use crate::video::{self, InputCopy};
use crate::workflow::{prepare_api_prompt, set_number, set_seeds, set_source};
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
    let deadline = Instant::now() + Duration::from_secs(cfg.generate_wait_secs);
    if let (Some(sound), Some(source)) = (&cfg.sound, &cfg.source) {
        set_number(
            &mut api,
            sound.frames_node_id,
            "value",
            source.frames as i64,
        )?;
        // The same workflow, but only up to the sound. ComfyUI keeps what it
        // has made, so the second run goes on from there.
        let only = [sound.old_node_id, sound.new_node_id];
        let volume = run(cfg, &api, &only, deadline, abort, |entry| {
            finished_previews(cfg, sound, entry)
        })?;
        let volume = volume.unwrap_or_else(|why| {
            eprintln!("bloomery-swap: the new part keeps its own loudness: {why}");
            0
        });
        set_number(&mut api, sound.volume_node_id, "volume", volume)?;
    }
    run(cfg, &api, &[], deadline, abort, |entry| {
        finished_file(cfg, entry)
    })
}

/// Run a prompt until `finished` finds in its history what it was for. With
/// `only`, ComfyUI runs these nodes and what they need, and no other.
fn run<T>(
    cfg: &SwapConfig,
    api: &Value,
    only: &[u32],
    deadline: Instant,
    abort: &AtomicBool,
    finished: impl Fn(&Value) -> Result<Option<T>, SwapError>,
) -> Result<T, SwapError> {
    let prompt_id = submit(cfg, api, only)?;
    let result = wait_for(cfg, &prompt_id, deadline, abort, finished);
    if result.is_err() {
        // A ComfyUI that the swap did not start is not stopped afterwards,
        // so work that nobody waits for would keep the card.
        interrupt_generation(cfg, &prompt_id);
    }
    result
}

/// The volume for the new sound, by the previews of both, or why there is
/// none. `None` while the prompt has not ended.
fn finished_previews(
    cfg: &SwapConfig,
    sound: &SoundNodes,
    entry: &Value,
) -> Result<Option<Result<i64, String>>, SwapError> {
    match entry.pointer("/status/status_str").and_then(Value::as_str) {
        Some("error") => return Err(generation_failed(entry)),
        Some("success") => {}
        _ => return Ok(None),
    }
    let level = |node_id: u32| {
        let file = entry
            .pointer(&format!("/outputs/{node_id}/audio/0"))
            .ok_or(format!("node {node_id} saved no preview"))?;
        let text = |name: &str| file.get(name).and_then(Value::as_str).unwrap_or("");
        let folder = match text("type") {
            "temp" => cfg.comfy_dir.join("temp"),
            _ => cfg.comfy_output_dir.clone(),
        };
        let path = folder.join(text("subfolder")).join(text("filename"));
        std::fs::read(&path)
            .map_err(|e| e.to_string())
            .and_then(|flac| loudness::level(&flac))
            .map_err(|why| format!("{}: {why}", path.display()))
    };
    Ok(Some(level(sound.old_node_id).and_then(|old| {
        Ok(loudness::volume(old, level(sound.new_node_id)?))
    })))
}

fn generation_failed(entry: &Value) -> SwapError {
    SwapError::Generate(format!("ComfyUI generation failed: {entry}"))
}

fn submit(cfg: &SwapConfig, api: &Value, only: &[u32]) -> Result<String, SwapError> {
    let client_id = format!(
        "bloomery-swap-{}",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0)
    );
    let mut payload = json!({ "prompt": api, "client_id": client_id });
    if !only.is_empty() {
        let only: Vec<String> = only.iter().map(u32::to_string).collect();
        payload["partial_execution_targets"] = json!(only);
    }
    let payload = payload.to_string();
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

fn wait_for<T>(
    cfg: &SwapConfig,
    prompt_id: &str,
    deadline: Instant,
    abort: &AtomicBool,
    finished: impl Fn(&Value) -> Result<Option<T>, SwapError>,
) -> Result<T, SwapError> {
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
                        if let Some(result) = finished(entry)? {
                            return Ok(result);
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
        Some("error") => Err(generation_failed(entry)),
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
