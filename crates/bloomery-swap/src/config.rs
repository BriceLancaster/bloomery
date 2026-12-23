use crate::error::SwapError;
use serde::Deserialize;
use std::env;
use std::path::PathBuf;

/// Timing and idle threshold for one swap.
#[derive(Debug, Clone)]
pub struct SwapPolicy {
    pub idle_limit_bytes: u64,
    pub vram_wait_ms: u64,
    pub poll_ms: u64,
    pub chat_wait_ms: u64,
}

/// Paths, ports, and timeouts. Defaults match Brice's Linux PC.
#[derive(Debug, Clone)]
pub struct SwapConfig {
    pub basalt_host: String,
    pub basalt_port: u16,
    pub basalt_launcher: PathBuf,
    pub basalt_log: PathBuf,
    pub comfy_host: String,
    pub comfy_port: u16,
    pub comfy_dir: PathBuf,
    pub comfy_python: PathBuf,
    pub comfy_workflow: PathBuf,
    pub comfy_output_dir: PathBuf,
    pub prompt_node_id: u32,
    pub lock_path: PathBuf,
    pub idle_vram_mib: u64,
    pub vram_wait_secs: u64,
    pub ready_wait_secs: u64,
    pub generate_wait_secs: u64,
    pub stop_wait_secs: u64,
    pub chat_wait_secs: u64,
    pub poll_ms: u64,
}

impl Default for SwapConfig {
    fn default() -> Self {
        Self {
            basalt_host: "127.0.0.1".into(),
            basalt_port: 8081,
            basalt_launcher: PathBuf::from("/home/brice/run-qwen4-basalt-64k.sh"),
            basalt_log: PathBuf::from("/tmp/qwen4-basalt-64k.log"),
            comfy_host: "127.0.0.1".into(),
            comfy_port: 8188,
            comfy_dir: PathBuf::from("/home/brice/AI/ComfyUI"),
            comfy_python: PathBuf::from("/home/brice/AI/ComfyUI/venv/bin/python"),
            comfy_workflow: PathBuf::from(
                "/home/brice/AI/ComfyUI/user/default/workflows/qwen-image-2.1-turbo.json",
            ),
            comfy_output_dir: PathBuf::from("/home/brice/AI/ComfyUI/output"),
            prompt_node_id: 5,
            lock_path: PathBuf::from("/tmp/bloomery-swap.lock"),
            idle_vram_mib: 4096,
            vram_wait_secs: 90,
            ready_wait_secs: 180,
            generate_wait_secs: 600,
            stop_wait_secs: 30,
            chat_wait_secs: 120,
            poll_ms: 250,
        }
    }
}

impl SwapConfig {
    pub fn policy(&self) -> SwapPolicy {
        SwapPolicy {
            idle_limit_bytes: self.idle_vram_mib.saturating_mul(1024 * 1024),
            vram_wait_ms: self.vram_wait_secs.saturating_mul(1000),
            poll_ms: self.poll_ms,
            chat_wait_ms: self.chat_wait_secs.saturating_mul(1000),
        }
    }

    pub fn load(path: Option<&PathBuf>) -> Result<Self, SwapError> {
        let mut cfg = Self::default();
        let file_path = path
            .cloned()
            .or_else(|| env::var_os("BLOOMERY_SWAP_CONFIG").map(PathBuf::from))
            .or_else(default_config_path);
        if let Some(file_path) = file_path {
            if file_path.exists() {
                let text = std::fs::read_to_string(&file_path).map_err(|e| {
                    SwapError::Config(format!("could not read {}: {e}", file_path.display()))
                })?;
                let file: FileConfig = toml::from_str(&text).map_err(|e| {
                    SwapError::Config(format!("could not parse {}: {e}", file_path.display()))
                })?;
                cfg.apply_file(file);
            } else if path.is_some() {
                return Err(SwapError::Config(format!(
                    "config file not found: {}",
                    file_path.display()
                )));
            }
        }
        cfg.apply_env();
        Ok(cfg)
    }

    fn apply_file(&mut self, file: FileConfig) {
        if let Some(v) = file.basalt.host {
            self.basalt_host = v;
        }
        if let Some(v) = file.basalt.port {
            self.basalt_port = v;
        }
        if let Some(v) = file.basalt.launcher {
            self.basalt_launcher = v;
        }
        if let Some(v) = file.basalt.log {
            self.basalt_log = v;
        }
        if let Some(v) = file.comfy.host {
            self.comfy_host = v;
        }
        if let Some(v) = file.comfy.port {
            self.comfy_port = v;
        }
        if let Some(v) = file.comfy.dir {
            self.comfy_dir = v;
        }
        if let Some(v) = file.comfy.python {
            self.comfy_python = v;
        }
        if let Some(v) = file.comfy.workflow {
            self.comfy_workflow = v;
        }
        if let Some(v) = file.comfy.output_dir {
            self.comfy_output_dir = v;
        }
        if let Some(v) = file.comfy.prompt_node_id {
            self.prompt_node_id = v;
        }
        if let Some(v) = file.swap.lock_path {
            self.lock_path = v;
        }
        if let Some(v) = file.swap.idle_vram_mib {
            self.idle_vram_mib = v;
        }
        if let Some(v) = file.swap.vram_wait_secs {
            self.vram_wait_secs = v;
        }
        if let Some(v) = file.swap.ready_wait_secs {
            self.ready_wait_secs = v;
        }
        if let Some(v) = file.swap.generate_wait_secs {
            self.generate_wait_secs = v;
        }
        if let Some(v) = file.swap.stop_wait_secs {
            self.stop_wait_secs = v;
        }
        if let Some(v) = file.swap.chat_wait_secs {
            self.chat_wait_secs = v;
        }
        if let Some(v) = file.swap.poll_ms {
            self.poll_ms = v;
        }
    }

    fn apply_env(&mut self) {
        if let Ok(v) = env::var("BLOOMERY_SWAP_BASALT_HOST") {
            self.basalt_host = v;
        }
        if let Ok(v) = env::var("BLOOMERY_SWAP_BASALT_PORT") {
            if let Ok(port) = v.parse() {
                self.basalt_port = port;
            }
        }
        if let Ok(v) = env::var("BLOOMERY_SWAP_BASALT_LAUNCHER") {
            self.basalt_launcher = PathBuf::from(v);
        }
        if let Ok(v) = env::var("BLOOMERY_SWAP_COMFY_PORT") {
            if let Ok(port) = v.parse() {
                self.comfy_port = port;
            }
        }
        if let Ok(v) = env::var("BLOOMERY_SWAP_COMFY_DIR") {
            self.comfy_dir = PathBuf::from(v);
        }
        if let Ok(v) = env::var("BLOOMERY_SWAP_WORKFLOW") {
            self.comfy_workflow = PathBuf::from(v);
        }
        if let Ok(v) = env::var("BLOOMERY_SWAP_LOCK") {
            self.lock_path = PathBuf::from(v);
        }
    }
}

fn default_config_path() -> Option<PathBuf> {
    if let Some(xdg) = env::var_os("XDG_CONFIG_HOME") {
        return Some(PathBuf::from(xdg).join("bloomery/swap.toml"));
    }
    env::var_os("HOME").map(|home| PathBuf::from(home).join(".config/bloomery/swap.toml"))
}

#[derive(Debug, Default, Deserialize)]
struct FileConfig {
    #[serde(default)]
    basalt: BasaltSection,
    #[serde(default)]
    comfy: ComfySection,
    #[serde(default)]
    swap: SwapSection,
}

#[derive(Debug, Default, Deserialize)]
struct BasaltSection {
    host: Option<String>,
    port: Option<u16>,
    launcher: Option<PathBuf>,
    log: Option<PathBuf>,
}

#[derive(Debug, Default, Deserialize)]
struct ComfySection {
    host: Option<String>,
    port: Option<u16>,
    dir: Option<PathBuf>,
    python: Option<PathBuf>,
    workflow: Option<PathBuf>,
    output_dir: Option<PathBuf>,
    prompt_node_id: Option<u32>,
}

#[derive(Debug, Default, Deserialize)]
struct SwapSection {
    lock_path: Option<PathBuf>,
    idle_vram_mib: Option<u64>,
    vram_wait_secs: Option<u64>,
    ready_wait_secs: Option<u64>,
    generate_wait_secs: Option<u64>,
    stop_wait_secs: Option<u64>,
    chat_wait_secs: Option<u64>,
    poll_ms: Option<u64>,
}
