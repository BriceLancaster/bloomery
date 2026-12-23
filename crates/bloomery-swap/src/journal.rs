use crate::config::{EngineKind, SwapConfig};
use crate::error::SwapError;
use crate::lock::restore_path;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

/// Durable record that a swap stopped the inference engine and still owes a restore.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RestoreJournal {
    pub basalt_was_running: bool,
    pub started_comfy: bool,
    #[serde(default)]
    pub engine: EngineKind,
    pub basalt_host: String,
    pub basalt_port: u16,
    pub basalt_launcher: PathBuf,
    pub basalt_log: PathBuf,
    #[serde(default = "default_host")]
    pub llama_host: String,
    #[serde(default = "default_llama_port")]
    pub llama_port: u16,
    #[serde(default)]
    pub llama_launcher: PathBuf,
    #[serde(default = "default_llama_log")]
    pub llama_log: PathBuf,
    #[serde(default = "default_llama_match")]
    pub llama_match: String,
    #[serde(default = "default_host")]
    pub ollama_host: String,
    #[serde(default = "default_ollama_port")]
    pub ollama_port: u16,
    #[serde(default)]
    pub ollama_model: String,
    #[serde(default)]
    pub ollama_launcher: PathBuf,
    #[serde(default = "default_ollama_log")]
    pub ollama_log: PathBuf,
    #[serde(default)]
    pub ollama_restore_models: Vec<String>,
    pub comfy_host: String,
    pub comfy_port: u16,
    pub ready_wait_secs: u64,
    pub stop_wait_secs: u64,
    pub poll_ms: u64,
}

fn default_host() -> String {
    "127.0.0.1".into()
}
fn default_llama_port() -> u16 {
    8080
}
fn default_llama_log() -> PathBuf {
    PathBuf::from("/tmp/llama-server.log")
}
fn default_llama_match() -> String {
    "llama-server".into()
}
fn default_ollama_port() -> u16 {
    11434
}
fn default_ollama_log() -> PathBuf {
    PathBuf::from("/tmp/ollama-serve.log")
}

impl RestoreJournal {
    pub fn from_config(cfg: &SwapConfig, basalt_was_running: bool, started_comfy: bool) -> Self {
        Self {
            basalt_was_running,
            started_comfy,
            engine: cfg.engine,
            basalt_host: cfg.basalt_host.clone(),
            basalt_port: cfg.basalt_port,
            basalt_launcher: cfg.basalt_launcher.clone(),
            basalt_log: cfg.basalt_log.clone(),
            llama_host: cfg.llama_host.clone(),
            llama_port: cfg.llama_port,
            llama_launcher: cfg.llama_launcher.clone(),
            llama_log: cfg.llama_log.clone(),
            llama_match: cfg.llama_match.clone(),
            ollama_host: cfg.ollama_host.clone(),
            ollama_port: cfg.ollama_port,
            ollama_model: cfg.ollama_model.clone(),
            ollama_launcher: cfg.ollama_launcher.clone(),
            ollama_log: cfg.ollama_log.clone(),
            ollama_restore_models: cfg.ollama_restore_models.clone(),
            comfy_host: cfg.comfy_host.clone(),
            comfy_port: cfg.comfy_port,
            ready_wait_secs: cfg.ready_wait_secs,
            stop_wait_secs: cfg.stop_wait_secs,
            poll_ms: cfg.poll_ms,
        }
    }

    pub fn apply_to(&self, cfg: &mut SwapConfig) {
        cfg.engine = self.engine;
        cfg.basalt_host = self.basalt_host.clone();
        cfg.basalt_port = self.basalt_port;
        cfg.basalt_launcher = self.basalt_launcher.clone();
        cfg.basalt_log = self.basalt_log.clone();
        cfg.llama_host = self.llama_host.clone();
        cfg.llama_port = self.llama_port;
        cfg.llama_launcher = self.llama_launcher.clone();
        cfg.llama_log = self.llama_log.clone();
        cfg.llama_match = self.llama_match.clone();
        cfg.ollama_host = self.ollama_host.clone();
        cfg.ollama_port = self.ollama_port;
        cfg.ollama_model = self.ollama_model.clone();
        cfg.ollama_launcher = self.ollama_launcher.clone();
        cfg.ollama_log = self.ollama_log.clone();
        cfg.ollama_restore_models = self.ollama_restore_models.clone();
        cfg.comfy_host = self.comfy_host.clone();
        cfg.comfy_port = self.comfy_port;
        cfg.ready_wait_secs = self.ready_wait_secs;
        cfg.stop_wait_secs = self.stop_wait_secs;
        cfg.poll_ms = self.poll_ms;
    }
}

pub fn journal_path_for(cfg: &SwapConfig) -> PathBuf {
    restore_path(&cfg.lock_path)
}

pub fn write_journal(path: &Path, journal: &RestoreJournal) -> Result<(), SwapError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                SwapError::Io(format!(
                    "could not create restore dir {}: {e}",
                    parent.display()
                ))
            })?;
        }
    }
    let tmp = path.with_extension("restore.tmp");
    let body = serde_json::to_vec_pretty(journal)
        .map_err(|e| SwapError::Io(format!("restore journal JSON: {e}")))?;
    fs::write(&tmp, body).map_err(|e| {
        SwapError::Io(format!(
            "could not write restore journal {}: {e}",
            tmp.display()
        ))
    })?;
    fs::rename(&tmp, path).map_err(|e| {
        SwapError::Io(format!(
            "could not publish restore journal {}: {e}",
            path.display()
        ))
    })?;
    Ok(())
}

pub fn read_journal(path: &Path) -> Result<Option<RestoreJournal>, SwapError> {
    if !path.exists() {
        return Ok(None);
    }
    let text = fs::read_to_string(path).map_err(|e| {
        SwapError::Io(format!(
            "could not read restore journal {}: {e}",
            path.display()
        ))
    })?;
    let journal = serde_json::from_str(&text).map_err(|e| {
        SwapError::Io(format!(
            "could not parse restore journal {}: {e}",
            path.display()
        ))
    })?;
    Ok(Some(journal))
}

pub fn clear_journal(path: &Path) -> Result<(), SwapError> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(SwapError::Io(format!(
            "could not clear restore journal {}: {err}",
            path.display()
        ))),
    }
}

pub fn journal_pending(path: &Path) -> bool {
    path.exists()
}
