use crate::chats;
use crate::comfy;
use crate::config::{EngineKind, SwapConfig};
use crate::daemon::{self, DaemonRelease};
use crate::error::SwapError;
use crate::host::Host;
use crate::http;
use crate::journal::{clear_journal, journal_path_for, write_journal, RestoreJournal};
use crate::ollama;
use crate::proc;
use crate::recover::{process_starttime, record_watchdog, watchdog_running};
use crate::slots::{self, SavedSlot};
use bloomery_core::vram::{process_vram_bytes, used_vram_bytes};
use std::fs::OpenOptions;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

pub struct LiveHost {
    cfg: SwapConfig,
    abort: Arc<AtomicBool>,
    comfy_child: Option<Child>,
    ollama_models: Vec<String>,
}

impl LiveHost {
    pub fn new(cfg: SwapConfig, abort: Arc<AtomicBool>) -> Self {
        let ollama_models = cfg.ollama_restore_models.clone();
        Self {
            cfg,
            abort,
            comfy_child: None,
            ollama_models,
        }
    }

    fn reap_comfy(&mut self) {
        let Some(mut child) = self.comfy_child.take() else {
            return;
        };
        match child.try_wait() {
            Ok(Some(_)) => {}
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
            }
            Err(_) => {
                let _ = child.wait();
            }
        }
    }
}

impl Host for LiveHost {
    fn basalt_running(&mut self) -> Result<bool, SwapError> {
        match self.cfg.engine {
            EngineKind::Ollama => ollama::occupant_running(&self.cfg),
            EngineKind::Basalt | EngineKind::LlamaCpp => Ok(http::port_open(
                self.cfg.engine_host(),
                self.cfg.engine_port(),
            )),
        }
    }

    fn stop_basalt(&mut self) -> Result<(), SwapError> {
        match self.cfg.engine {
            EngineKind::Basalt => proc::stop_matching(
                self.cfg.basalt_port,
                Duration::from_secs(self.cfg.stop_wait_secs),
                |cmd| cmd.contains("basalt"),
                "Basalt",
            ),
            EngineKind::LlamaCpp => {
                let needle = self.cfg.llama_match.clone();
                proc::stop_matching(
                    self.cfg.llama_port,
                    Duration::from_secs(self.cfg.stop_wait_secs),
                    |cmd| {
                        cmd.contains(&needle)
                            || cmd.contains("llama-server")
                            || cmd.contains("llama.cpp")
                    },
                    "llama.cpp",
                )
            }
            EngineKind::Ollama => {
                let unloaded = ollama::unload_loaded_models(&self.cfg)?;
                if !unloaded.is_empty() {
                    self.ollama_models = unloaded;
                    self.cfg.ollama_restore_models = self.ollama_models.clone();
                }
                Ok(())
            }
        }
    }

    fn start_basalt(&mut self) -> Result<(), SwapError> {
        match self.cfg.engine {
            EngineKind::Ollama => {
                let models = if !self.ollama_models.is_empty() {
                    self.ollama_models.clone()
                } else {
                    self.cfg.ollama_restore_models.clone()
                };
                ollama::load_models(&self.cfg, &models)
            }
            EngineKind::Basalt | EngineKind::LlamaCpp => self.start_process_engine(),
        }
    }

    fn comfy_running(&mut self) -> Result<bool, SwapError> {
        Ok(http::port_open(&self.cfg.comfy_host, self.cfg.comfy_port))
    }

    fn start_comfy(&mut self) -> Result<(), SwapError> {
        if http::port_open(&self.cfg.comfy_host, self.cfg.comfy_port) {
            return Ok(());
        }
        let log_path = std::env::temp_dir().join("bloomery-swap-comfy.log");
        let log = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)
            .map_err(|e| SwapError::Io(format!("ComfyUI log: {e}")))?;
        let log_err = log
            .try_clone()
            .map_err(|e| SwapError::Io(format!("ComfyUI log clone: {e}")))?;
        let child = Command::new(&self.cfg.comfy_python)
            .arg("main.py")
            .arg("--listen")
            .arg(&self.cfg.comfy_host)
            .arg("--port")
            .arg(self.cfg.comfy_port.to_string())
            .args(&self.cfg.comfy_args)
            .current_dir(&self.cfg.comfy_dir)
            .stdin(Stdio::null())
            .stdout(Stdio::from(log))
            .stderr(Stdio::from(log_err))
            .process_group(0)
            .spawn()
            .map_err(|e| SwapError::Host(format!("start ComfyUI: {e}")))?;
        self.comfy_child = Some(child);
        Ok(())
    }

    fn stop_comfy(&mut self) -> Result<(), SwapError> {
        let stop_result = proc::stop_matching(
            self.cfg.comfy_port,
            Duration::from_secs(self.cfg.stop_wait_secs),
            |cmd| cmd.contains("main.py") || cmd.contains("ComfyUI"),
            "ComfyUI",
        );
        self.reap_comfy();
        stop_result
    }

    fn wait_comfy_ready(&mut self) -> Result<(), SwapError> {
        comfy::wait_ready(&self.cfg, self.abort.as_ref())
    }

    fn generate(&mut self, prompt: &str) -> Result<PathBuf, SwapError> {
        if self.abort.load(Ordering::SeqCst) {
            return Err(SwapError::Interrupted);
        }
        comfy::generate(&self.cfg, prompt, self.abort.as_ref())
    }

    fn used_vram_bytes(&mut self) -> Option<u64> {
        used_vram_bytes(nvidia_smi)
    }

    fn own_vram_bytes(&mut self) -> Option<u64> {
        process_vram_bytes(nvidia_smi, std::process::id())
    }

    fn sleep_ms(&mut self, ms: u64) {
        std::thread::sleep(Duration::from_millis(ms));
    }

    fn aborted(&self) -> bool {
        self.abort.load(Ordering::SeqCst)
    }

    fn chats_in_flight(&mut self) -> bool {
        chats::established_on_port(self.cfg.engine_port()) > 0
    }

    fn release_daemon(&mut self) -> Result<DaemonRelease, SwapError> {
        match &self.cfg.daemon {
            Some(address) => daemon::release(address),
            None => Ok(DaemonRelease::Off),
        }
    }

    fn note_restore_needed(&mut self, started_comfy: bool) -> Result<(), SwapError> {
        if self.cfg.engine == EngineKind::Ollama {
            let loaded = ollama::loaded_models(&self.cfg)?;
            if !loaded.is_empty() {
                self.ollama_models = loaded;
                self.cfg.ollama_restore_models = self.ollama_models.clone();
            } else if self.cfg.ollama_restore_models.is_empty() && !self.cfg.ollama_model.is_empty()
            {
                self.cfg.ollama_restore_models = vec![self.cfg.ollama_model.clone()];
                self.ollama_models = self.cfg.ollama_restore_models.clone();
            }
        }
        let path = journal_path_for(&self.cfg);
        let journal = RestoreJournal::from_config(&self.cfg, true, started_comfy);
        write_journal(&path, &journal)?;
        spawn_restore_watchdog(&path, self.cfg.config_path.as_deref())?;
        Ok(())
    }

    fn clear_restore_needed(&mut self) -> Result<(), SwapError> {
        clear_journal(&journal_path_for(&self.cfg))
    }

    fn save_engine_slots(&mut self) -> Result<Vec<SavedSlot>, SwapError> {
        if self.cfg.engine != EngineKind::LlamaCpp || !self.cfg.llama_save_slots {
            return Ok(Vec::new());
        }
        slots::save_slots(
            &self.cfg.llama_host,
            self.cfg.llama_port,
            Duration::from_secs(self.cfg.stop_wait_secs.max(1)),
        )
    }

    fn restore_engine_slots(&mut self, saved: &[SavedSlot]) -> Result<usize, SwapError> {
        if self.cfg.engine != EngineKind::LlamaCpp || saved.is_empty() {
            return Ok(0);
        }
        slots::wait_healthy(
            &self.cfg.llama_host,
            self.cfg.llama_port,
            Duration::from_secs(self.cfg.ready_wait_secs),
            Duration::from_millis(self.cfg.poll_ms.max(50)),
        )?;
        slots::restore_slots(
            &self.cfg.llama_host,
            self.cfg.llama_port,
            saved,
            Duration::from_secs(self.cfg.stop_wait_secs.max(1)),
        )
    }
}

impl LiveHost {
    fn start_process_engine(&mut self) -> Result<(), SwapError> {
        if http::port_open(self.cfg.engine_host(), self.cfg.engine_port()) {
            return Ok(());
        }
        let label = self.cfg.engine_label();
        let launcher = self.cfg.engine_launcher().clone();
        let log_path = self.cfg.engine_log().clone();
        if launcher.as_os_str().is_empty() || !launcher.exists() {
            return Err(SwapError::Host(format!(
                "{label} launcher missing: {}",
                launcher.display()
            )));
        }
        spawn_launcher(&launcher, &log_path, label)?;
        let deadline = std::time::Instant::now() + Duration::from_secs(self.cfg.ready_wait_secs);
        while std::time::Instant::now() < deadline {
            if http::port_open(self.cfg.engine_host(), self.cfg.engine_port()) {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(self.cfg.poll_ms.max(50)));
        }
        Err(SwapError::Host(format!(
            "{label} did not listen after restore"
        )))
    }
}

pub(crate) fn spawn_launcher(
    launcher: &Path,
    log_path: &Path,
    label: &str,
) -> Result<(), SwapError> {
    let log = OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path)
        .map_err(|e| SwapError::Io(format!("{label} log: {e}")))?;
    let log_err = log
        .try_clone()
        .map_err(|e| SwapError::Io(format!("{label} log clone: {e}")))?;
    proc::spawn_detached(launcher, log, log_err)
        .map_err(|e| SwapError::Host(format!("start {label}: {e}")))?;
    Ok(())
}

fn wait_for_starttime(pid: u32) -> Option<String> {
    for _ in 0..20 {
        if let Some(starttime) = process_starttime(pid) {
            return Some(starttime);
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    None
}

pub fn spawn_restore_watchdog(journal: &Path, config: Option<&Path>) -> Result<(), SwapError> {
    let exe = std::env::current_exe()
        .map_err(|e| SwapError::Io(format!("could not find bloomery-swap binary: {e}")))?;
    spawn_restore_watchdog_with(&exe, journal, config)
}

pub fn spawn_restore_watchdog_with(
    exe: &Path,
    journal: &Path,
    config: Option<&Path>,
) -> Result<(), SwapError> {
    if watchdog_running(journal) {
        return Ok(());
    }
    let pid = std::process::id();
    let starttime = process_starttime(pid).unwrap_or_else(|| "0".into());
    let mut command = Command::new(exe);
    if let Some(config) = config {
        command.arg("--config").arg(config);
    }
    let child = command
        .arg("--watch-restore")
        .arg(journal)
        .arg(pid.to_string())
        .arg(starttime)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .process_group(0)
        .spawn()
        .map_err(|e| SwapError::Host(format!("start restore watchdog: {e}")))?;
    let watch_pid = child.id();
    let watch_start = wait_for_starttime(watch_pid).unwrap_or_else(|| "0".into());
    record_watchdog(journal, watch_pid, &watch_start)?;
    std::thread::spawn(move || {
        let mut child = child;
        let _ = child.wait();
    });
    Ok(())
}

impl Drop for LiveHost {
    fn drop(&mut self) {
        self.reap_comfy();
    }
}

fn nvidia_smi(cmd: &str, args: &[&str]) -> std::io::Result<String> {
    let output = Command::new(cmd).args(args).output()?;
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

pub fn install_abort_handler(flag: Arc<AtomicBool>) {
    let _ = ABORT_FLAG.set(flag);
    unsafe {
        libc::signal(libc::SIGINT, handle_abort as *const () as usize);
        libc::signal(libc::SIGTERM, handle_abort as *const () as usize);
        libc::signal(libc::SIGHUP, handle_abort as *const () as usize);
    }
}

static ABORT_FLAG: std::sync::OnceLock<Arc<AtomicBool>> = std::sync::OnceLock::new();

extern "C" fn handle_abort(_sig: i32) {
    if let Some(flag) = ABORT_FLAG.get() {
        flag.store(true, Ordering::SeqCst);
    }
}
