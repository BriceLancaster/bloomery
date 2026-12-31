use crate::config::SwapConfig;
use crate::error::SwapError;
use crate::host::Host;
use crate::journal::{clear_journal, journal_path_for, read_journal, RestoreJournal};
use crate::live::LiveHost;
use crate::lock::{swap_in_progress, SwapLock};
use crate::proc;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Duration;

/// Restore the engine after a swap died, if that swap owed a restore.
///
/// Returns `Ok(true)` when the engine was started. Returns `Ok(false)` when
/// nothing was owed, a swap still holds the lock, or it was already up.
pub fn recover_abandoned(cfg: &SwapConfig) -> Result<bool, SwapError> {
    recover_abandoned_at(&cfg.lock_path, cfg)
}

/// Recover using the journal beside `lock_path`. The daemon calls this with
/// its passthrough lock path so it does not depend on swap.toml being loaded.
pub fn recover_abandoned_at(
    lock_path: &std::path::Path,
    cfg: &SwapConfig,
) -> Result<bool, SwapError> {
    let path = crate::lock::restore_path(lock_path);
    if read_journal(&path)?.is_none() {
        return Ok(false);
    }
    if swap_in_progress(lock_path) {
        return Ok(false);
    }
    let _lock = match SwapLock::acquire(lock_path) {
        Ok(lock) => lock,
        Err(SwapError::Busy) => return Ok(false),
        Err(err) => return Err(err),
    };
    let mut locked_cfg = cfg.clone();
    locked_cfg.lock_path = lock_path.to_path_buf();
    recover_abandoned_locked(&locked_cfg)
}

/// Same as [`recover_abandoned`], for a caller that already holds the swap lock.
pub fn recover_abandoned_locked(cfg: &SwapConfig) -> Result<bool, SwapError> {
    let path = journal_path_for(cfg);
    let Some(journal) = read_journal(&path)? else {
        return Ok(false);
    };
    if !journal.basalt_was_running {
        clear_journal(&path)?;
        return Ok(false);
    }
    let mut live_cfg = cfg.clone();
    journal.apply_to(&mut live_cfg)?;
    let abort = Arc::new(AtomicBool::new(false));
    let mut host = LiveHost::new(live_cfg, abort);
    recover_with_host(&mut host, cfg, &journal)
}

/// Starts an engine that is not running, for a caller that holds the swap
/// lock. Not while ComfyUI is up: the card would not hold both.
pub fn start_stopped_engine(cfg: &SwapConfig) -> Result<(), SwapError> {
    let mut host = LiveHost::new(cfg.clone(), Arc::new(AtomicBool::new(false)));
    if host.basalt_running()? {
        return Ok(());
    }
    if host.comfy_running()? {
        return Err(SwapError::ComfyConflict { images: Vec::new() });
    }
    host.start_basalt()
}

pub fn recover_with_host(
    host: &mut dyn Host,
    cfg: &SwapConfig,
    journal: &RestoreJournal,
) -> Result<bool, SwapError> {
    let path = journal_path_for(cfg);
    if !journal.basalt_was_running {
        clear_journal(&path)?;
        host.clear_restore_needed()?;
        return Ok(false);
    }
    if journal.started_comfy && host.comfy_running()? {
        host.stop_comfy()?;
    }
    if host.comfy_running()? {
        return Err(SwapError::ComfyConflict { images: Vec::new() });
    }
    if host.basalt_running()? {
        clear_journal(&path)?;
        host.clear_restore_needed()?;
        return Ok(false);
    }
    host.start_basalt()?;
    clear_journal(&path)?;
    host.clear_restore_needed()?;
    Ok(true)
}

/// True when a restore journal is sitting beside `lock_path`.
pub fn restore_pending(lock_path: &std::path::Path) -> bool {
    crate::lock::restore_path(lock_path).exists()
}

/// Why a restore watchdog stopped waiting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WatchEnd {
    /// The swap finished and cleared its restore journal.
    JournalCleared,
    /// The watched swap process exited while a restore was still owed.
    ParentGone,
}

/// Wait until the restore journal is cleared or the watched process exits.
pub fn wait_for_restore_watch(journal: &std::path::Path, pid: u32, starttime: &str) -> WatchEnd {
    loop {
        if !journal.exists() {
            return WatchEnd::JournalCleared;
        }
        if !parent_still_running(pid, starttime) {
            return WatchEnd::ParentGone;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

pub fn watchdog_pid_path(journal: &std::path::Path) -> std::path::PathBuf {
    let mut path = journal.as_os_str().to_os_string();
    path.push(".watch");
    std::path::PathBuf::from(path)
}

/// True when a restore watchdog recorded in `journal.watch` is still alive.
pub fn watchdog_running(journal: &std::path::Path) -> bool {
    let Ok(text) = std::fs::read_to_string(watchdog_pid_path(journal)) else {
        return false;
    };
    let mut parts = text.split_whitespace();
    let Some(pid) = parts.next().and_then(|p| p.parse().ok()) else {
        return false;
    };
    let Some(starttime) = parts.next() else {
        return false;
    };
    parent_still_running(pid, starttime)
}

pub fn record_watchdog(
    journal: &std::path::Path,
    pid: u32,
    starttime: &str,
) -> Result<(), SwapError> {
    std::fs::write(watchdog_pid_path(journal), format!("{pid} {starttime}\n")).map_err(|e| {
        SwapError::Io(format!(
            "could not record restore watchdog for {}: {e}",
            journal.display()
        ))
    })
}

pub fn clear_watchdog_record(journal: &std::path::Path) {
    let _ = std::fs::remove_file(watchdog_pid_path(journal));
}

/// Wait until `pid` with `starttime` is gone. Used by the crash watchdog.
pub fn wait_for_parent_exit(pid: u32, starttime: &str) {
    loop {
        if !parent_still_running(pid, starttime) {
            return;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

pub fn parent_still_running(pid: u32, starttime: &str) -> bool {
    if proc::pid_is_gone(pid) {
        return false;
    }
    match process_starttime(pid) {
        Some(seen) => seen == starttime,
        None => false,
    }
}

pub fn process_starttime(pid: u32) -> Option<String> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let after = stat.rsplit_once(')')?.1;
    after.split_whitespace().nth(19).map(str::to_string)
}
