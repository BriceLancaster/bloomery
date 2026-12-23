use crate::comfy;
use crate::config::SwapConfig;
use crate::error::SwapError;
use crate::host::Host;
use crate::http;
use crate::proc;
use bloomery_core::vram::{process_vram_bytes, used_vram_bytes};
use std::fs::OpenOptions;
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

pub struct LiveHost {
    cfg: SwapConfig,
    abort: Arc<AtomicBool>,
    comfy_child: Option<Child>,
}

impl LiveHost {
    pub fn new(cfg: SwapConfig, abort: Arc<AtomicBool>) -> Self {
        Self {
            cfg,
            abort,
            comfy_child: None,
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
        Ok(http::port_open(&self.cfg.basalt_host, self.cfg.basalt_port))
    }

    fn stop_basalt(&mut self) -> Result<(), SwapError> {
        proc::stop_matching(
            self.cfg.basalt_port,
            Duration::from_secs(self.cfg.stop_wait_secs),
            |cmd| cmd.contains("basalt"),
            "Basalt",
        )
    }

    fn start_basalt(&mut self) -> Result<(), SwapError> {
        if http::port_open(&self.cfg.basalt_host, self.cfg.basalt_port) {
            return Ok(());
        }
        if !self.cfg.basalt_launcher.exists() {
            return Err(SwapError::Host(format!(
                "Basalt launcher missing: {}",
                self.cfg.basalt_launcher.display()
            )));
        }
        let log = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.cfg.basalt_log)
            .map_err(|e| SwapError::Io(format!("Basalt log: {e}")))?;
        let log_err = log
            .try_clone()
            .map_err(|e| SwapError::Io(format!("Basalt log clone: {e}")))?;
        Command::new(&self.cfg.basalt_launcher)
            .stdin(Stdio::null())
            .stdout(Stdio::from(log))
            .stderr(Stdio::from(log_err))
            .process_group(0)
            .spawn()
            .map_err(|e| SwapError::Host(format!("start Basalt: {e}")))?;
        let deadline = std::time::Instant::now() + Duration::from_secs(self.cfg.ready_wait_secs);
        while std::time::Instant::now() < deadline {
            if self.abort.load(Ordering::SeqCst) {
                return Err(SwapError::Interrupted);
            }
            if http::port_open(&self.cfg.basalt_host, self.cfg.basalt_port) {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(self.cfg.poll_ms.max(50)));
        }
        Err(SwapError::Host(
            "Basalt did not listen after restore".into(),
        ))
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
        comfy::wait_ready(&self.cfg)
    }

    fn generate(&mut self, prompt: &str) -> Result<PathBuf, SwapError> {
        if self.abort.load(Ordering::SeqCst) {
            return Err(SwapError::Interrupted);
        }
        comfy::generate_image(&self.cfg, prompt)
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
