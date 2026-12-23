use crate::config::SwapConfig;
use crate::error::SwapError;
use crate::lock::restore_path;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

/// Durable record that a swap stopped Basalt and still owes a restore.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RestoreJournal {
    pub basalt_was_running: bool,
    pub started_comfy: bool,
    pub basalt_host: String,
    pub basalt_port: u16,
    pub basalt_launcher: PathBuf,
    pub basalt_log: PathBuf,
    pub comfy_host: String,
    pub comfy_port: u16,
    pub ready_wait_secs: u64,
    pub stop_wait_secs: u64,
    pub poll_ms: u64,
}

impl RestoreJournal {
    pub fn from_config(cfg: &SwapConfig, basalt_was_running: bool, started_comfy: bool) -> Self {
        Self {
            basalt_was_running,
            started_comfy,
            basalt_host: cfg.basalt_host.clone(),
            basalt_port: cfg.basalt_port,
            basalt_launcher: cfg.basalt_launcher.clone(),
            basalt_log: cfg.basalt_log.clone(),
            comfy_host: cfg.comfy_host.clone(),
            comfy_port: cfg.comfy_port,
            ready_wait_secs: cfg.ready_wait_secs,
            stop_wait_secs: cfg.stop_wait_secs,
            poll_ms: cfg.poll_ms,
        }
    }

    pub fn apply_to(&self, cfg: &mut SwapConfig) {
        cfg.basalt_host = self.basalt_host.clone();
        cfg.basalt_port = self.basalt_port;
        cfg.basalt_launcher = self.basalt_launcher.clone();
        cfg.basalt_log = self.basalt_log.clone();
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
