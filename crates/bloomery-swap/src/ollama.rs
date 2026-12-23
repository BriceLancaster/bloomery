use crate::config::SwapConfig;
use crate::error::SwapError;
use crate::http;
use serde::Deserialize;
use std::time::{Duration, Instant};

#[derive(Debug, Deserialize)]
struct PsResponse {
    #[serde(default)]
    models: Vec<PsModel>,
}

#[derive(Debug, Deserialize)]
struct PsModel {
    #[serde(default)]
    name: String,
    #[serde(default)]
    model: String,
}

impl PsModel {
    fn id(&self) -> Option<String> {
        if !self.name.is_empty() {
            Some(self.name.clone())
        } else if !self.model.is_empty() {
            Some(self.model.clone())
        } else {
            None
        }
    }
}

pub fn loaded_models(cfg: &SwapConfig) -> Result<Vec<String>, SwapError> {
    if !http::port_open(cfg.engine_host(), cfg.engine_port()) {
        return Ok(Vec::new());
    }
    let resp = http::request(
        cfg.engine_host(),
        cfg.engine_port(),
        "GET",
        "/api/ps",
        None,
        Duration::from_secs(5),
    )?;
    if resp.status != 200 {
        return Err(SwapError::Host(format!(
            "Ollama /api/ps returned HTTP {}",
            resp.status
        )));
    }
    let parsed: PsResponse = serde_json::from_str(&resp.body)
        .map_err(|e| SwapError::Host(format!("Ollama /api/ps JSON: {e}")))?;
    Ok(parsed.models.into_iter().filter_map(|m| m.id()).collect())
}

pub fn occupant_running(cfg: &SwapConfig) -> Result<bool, SwapError> {
    Ok(!loaded_models(cfg)?.is_empty())
}

pub fn unload_loaded_models(cfg: &SwapConfig) -> Result<Vec<String>, SwapError> {
    let models = loaded_models(cfg)?;
    for model in &models {
        generate(cfg, model, true)?;
    }
    wait_until(cfg, |loaded| loaded.is_empty(), "Ollama did not unload")?;
    Ok(models)
}

pub fn load_models(cfg: &SwapConfig, models: &[String]) -> Result<(), SwapError> {
    let mut wanted = models.to_vec();
    if wanted.is_empty() && !cfg.ollama_model.is_empty() {
        wanted.push(cfg.ollama_model.clone());
    }
    if wanted.is_empty() {
        return Ok(());
    }
    ensure_server(cfg)?;
    for model in &wanted {
        generate(cfg, model, false)?;
    }
    wait_until(
        cfg,
        |loaded| {
            wanted
                .iter()
                .all(|model| loaded.iter().any(|name| name == model))
        },
        "Ollama did not load the model",
    )
}

fn ensure_server(cfg: &SwapConfig) -> Result<(), SwapError> {
    if http::port_open(cfg.engine_host(), cfg.engine_port()) {
        return Ok(());
    }
    if cfg.ollama_launcher.as_os_str().is_empty() || !cfg.ollama_launcher.exists() {
        return Err(SwapError::Host(
            "Ollama is not listening and no launcher is configured".into(),
        ));
    }
    crate::live::spawn_launcher(&cfg.ollama_launcher, &cfg.ollama_log, "Ollama")?;
    let deadline = Instant::now() + Duration::from_secs(cfg.ready_wait_secs);
    while Instant::now() < deadline {
        if http::port_open(cfg.engine_host(), cfg.engine_port()) {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(cfg.poll_ms.max(50)));
    }
    Err(SwapError::Host(
        "Ollama did not listen after restore".into(),
    ))
}

fn generate(cfg: &SwapConfig, model: &str, unload: bool) -> Result<(), SwapError> {
    let body = if unload {
        serde_json::json!({
            "model": model,
            "prompt": "",
            "stream": false,
            "keep_alive": 0
        })
    } else {
        serde_json::json!({
            "model": model,
            "prompt": "",
            "stream": false
        })
    }
    .to_string();
    let resp = http::request(
        cfg.engine_host(),
        cfg.engine_port(),
        "POST",
        "/api/generate",
        Some(&body),
        Duration::from_secs(cfg.ready_wait_secs.max(5)),
    )?;
    if resp.status != 200 {
        return Err(SwapError::Host(format!(
            "Ollama /api/generate returned HTTP {}: {}",
            resp.status, resp.body
        )));
    }
    Ok(())
}

fn wait_until(
    cfg: &SwapConfig,
    ready: impl Fn(&[String]) -> bool,
    timeout_msg: &str,
) -> Result<(), SwapError> {
    let deadline = Instant::now() + Duration::from_secs(cfg.ready_wait_secs.max(1));
    loop {
        let loaded = loaded_models(cfg)?;
        if ready(&loaded) {
            return Ok(());
        }
        if Instant::now() >= deadline {
            return Err(SwapError::Host(timeout_msg.into()));
        }
        std::thread::sleep(Duration::from_millis(cfg.poll_ms.max(50)));
    }
}
