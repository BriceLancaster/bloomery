use crate::daemon::DaemonAddress;
use crate::error::SwapError;
use serde::{Deserialize, Serialize};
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

/// Local inference engine that currently holds the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum EngineKind {
    #[default]
    #[serde(rename = "basalt")]
    Basalt,
    #[serde(rename = "llama.cpp", alias = "llama-cpp", alias = "llamacpp")]
    LlamaCpp,
    #[serde(rename = "ollama")]
    Ollama,
}

impl EngineKind {
    pub fn parse(value: &str) -> Result<Self, SwapError> {
        match value.trim().to_ascii_lowercase().as_str() {
            "basalt" => Ok(Self::Basalt),
            "llama.cpp" | "llama-cpp" | "llamacpp" => Ok(Self::LlamaCpp),
            "ollama" => Ok(Self::Ollama),
            other => Err(SwapError::Config(format!(
                "unknown engine kind {other:?}; use basalt, llama.cpp, or ollama"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Basalt => "basalt",
            Self::LlamaCpp => "llama.cpp",
            Self::Ollama => "ollama",
        }
    }
}

/// What one swap makes in ComfyUI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Media {
    #[default]
    Picture,
    Video,
}

impl Media {
    /// The name of the list of finished files in an answer.
    pub fn output_key(self) -> &'static str {
        match self {
            Self::Picture => "images",
            Self::Video => "videos",
        }
    }
}

/// A file that a video starts from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceFile {
    pub path: PathBuf,
    pub kind: SourceKind,
    /// The node that loads it.
    pub node_id: u32,
    /// How many pictures a video has, and 0 for a picture.
    pub frames: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceKind {
    Picture,
    /// A finished video that gets longer.
    Video,
}

/// `[video]` in swap.toml: the workflows that make videos (`crate::video`).
/// Without any, the swap makes pictures only.
#[derive(Debug, Clone, Default)]
pub struct VideoConfig {
    pub text: Option<VideoWorkflow>,
    pub picture: Option<VideoWorkflow>,
    /// Makes a finished video longer.
    pub extend: Option<VideoWorkflow>,
    /// `None` waits as long as for a picture (`generate_wait_secs`).
    pub generate_wait_secs: Option<u64>,
    /// Extra arguments for a ComfyUI that the swap starts for a video.
    pub comfy_args: Vec<String>,
}

/// One saved workflow and the nodes that the swap fills in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VideoWorkflow {
    pub workflow: PathBuf,
    pub prompt_node_id: u32,
    /// The node that loads the starting picture (`LoadImage`) or the video
    /// that gets longer (`LoadVideo`).
    pub source_node_id: Option<u32>,
    /// Only for a video that gets longer. Without it, the new part keeps the
    /// loudness that the model gave it.
    pub sound: Option<SoundNodes>,
}

/// `[video.extend.sound]`: the nodes by which the swap makes the new part as
/// loud as the end of the old one (`crate::loudness`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SoundNodes {
    /// `PrimitiveInt`: gets the number of frames of the old video.
    pub frames_node_id: u32,
    /// `PreviewAudio`: the end of the old sound, turned down by 12 dB.
    pub old_node_id: u32,
    /// `PreviewAudio`: the new sound, turned down by 12 dB.
    pub new_node_id: u32,
    /// `AudioAdjustVolume`: gets the dB by which the new sound changes.
    pub volume_node_id: u32,
}

/// Paths, ports, and timeouts. Defaults match Brice's Linux PC.
#[derive(Debug, Clone)]
pub struct SwapConfig {
    /// File named by `--config`, passed on to the restore watchdog so it
    /// restores with the same launcher.
    pub config_path: Option<PathBuf>,
    pub engine: EngineKind,
    pub basalt_host: String,
    pub basalt_port: u16,
    pub basalt_launcher: PathBuf,
    pub basalt_log: PathBuf,
    pub llama_host: String,
    pub llama_port: u16,
    pub llama_launcher: PathBuf,
    pub llama_log: PathBuf,
    pub llama_match: String,
    /// Save llama-server's conversation slots before a swap stops it and
    /// restore them after (`crate::slots`). Needs the server started with
    /// `--slot-save-path`. Off by default.
    pub llama_save_slots: bool,
    pub ollama_host: String,
    pub ollama_port: u16,
    pub ollama_model: String,
    pub ollama_launcher: PathBuf,
    pub ollama_log: PathBuf,
    pub ollama_restore_models: Vec<String>,
    pub comfy_host: String,
    pub comfy_port: u16,
    pub comfy_dir: PathBuf,
    pub comfy_python: PathBuf,
    pub comfy_workflow: PathBuf,
    pub comfy_output_dir: PathBuf,
    pub prompt_node_id: u32,
    /// Extra arguments for a ComfyUI that the swap starts. Empty for pictures.
    pub comfy_args: Vec<String>,
    /// What `comfy_workflow` makes. [`SwapConfig::for_video`] sets it.
    pub media: Media,
    /// What a video starts from, when it is more than a prompt.
    pub source: Option<SourceFile>,
    /// Set with `source`, for a video that gets longer.
    pub sound: Option<SoundNodes>,
    pub video: VideoConfig,
    /// bloomery-daemon, asked to save its agents before the engine stops
    /// (`crate::daemon`). `None` leaves them to lose their memory.
    pub daemon: Option<DaemonAddress>,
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
            config_path: None,
            engine: EngineKind::Basalt,
            basalt_host: "127.0.0.1".into(),
            basalt_port: 8081,
            basalt_launcher: PathBuf::from("/home/brice/run-qwen4-basalt-64k.sh"),
            basalt_log: PathBuf::from("/tmp/qwen4-basalt-64k.log"),
            llama_host: "127.0.0.1".into(),
            llama_port: 8080,
            llama_launcher: PathBuf::new(),
            llama_log: PathBuf::from("/tmp/llama-server.log"),
            llama_match: "llama-server".into(),
            llama_save_slots: false,
            ollama_host: "127.0.0.1".into(),
            ollama_port: 11434,
            ollama_model: String::new(),
            ollama_launcher: PathBuf::new(),
            ollama_log: PathBuf::from("/tmp/ollama-serve.log"),
            ollama_restore_models: Vec::new(),
            comfy_host: "127.0.0.1".into(),
            comfy_port: 8188,
            comfy_dir: PathBuf::from("/home/brice/AI/ComfyUI"),
            comfy_python: PathBuf::from("/home/brice/AI/ComfyUI/venv/bin/python"),
            comfy_workflow: PathBuf::from(
                "/home/brice/AI/ComfyUI/user/default/workflows/qwen-image-2.1-turbo.json",
            ),
            comfy_output_dir: PathBuf::from("/home/brice/AI/ComfyUI/output"),
            prompt_node_id: 5,
            comfy_args: Vec::new(),
            media: Media::Picture,
            source: None,
            sound: None,
            video: VideoConfig::default(),
            daemon: None,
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

    pub fn engine_host(&self) -> &str {
        match self.engine {
            EngineKind::Basalt => &self.basalt_host,
            EngineKind::LlamaCpp => &self.llama_host,
            EngineKind::Ollama => &self.ollama_host,
        }
    }

    pub fn engine_port(&self) -> u16 {
        match self.engine {
            EngineKind::Basalt => self.basalt_port,
            EngineKind::LlamaCpp => self.llama_port,
            EngineKind::Ollama => self.ollama_port,
        }
    }

    pub fn engine_launcher(&self) -> &PathBuf {
        match self.engine {
            EngineKind::Basalt => &self.basalt_launcher,
            EngineKind::LlamaCpp => &self.llama_launcher,
            EngineKind::Ollama => &self.ollama_launcher,
        }
    }

    pub fn engine_log(&self) -> &PathBuf {
        match self.engine {
            EngineKind::Basalt => &self.basalt_log,
            EngineKind::LlamaCpp => &self.llama_log,
            EngineKind::Ollama => &self.ollama_log,
        }
    }

    pub fn engine_label(&self) -> &'static str {
        match self.engine {
            EngineKind::Basalt => "Basalt",
            EngineKind::LlamaCpp => "llama.cpp",
            EngineKind::Ollama => "Ollama",
        }
    }

    pub fn load(path: Option<&PathBuf>) -> Result<Self, SwapError> {
        let mut cfg = Self {
            config_path: path.cloned(),
            ..Self::default()
        };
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
                cfg.apply_file(file)?;
            } else if path.is_some() {
                return Err(SwapError::Config(format!(
                    "config file not found: {}",
                    file_path.display()
                )));
            }
        }
        cfg.apply_env()?;
        Ok(cfg)
    }

    fn apply_file(&mut self, file: FileConfig) -> Result<(), SwapError> {
        if let Some(v) = file.engine.kind {
            self.engine = EngineKind::parse(&v)?;
        }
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
        if let Some(v) = file.llama.host {
            self.llama_host = v;
        }
        if let Some(v) = file.llama.port {
            self.llama_port = v;
        }
        if let Some(v) = file.llama.launcher {
            self.llama_launcher = v;
        }
        if let Some(v) = file.llama.log {
            self.llama_log = v;
        }
        if let Some(v) = file.llama.r#match {
            self.llama_match = v;
        }
        if let Some(v) = file.llama.save_slots {
            self.llama_save_slots = v;
        }
        if let Some(v) = file.ollama.host {
            self.ollama_host = v;
        }
        if let Some(v) = file.ollama.port {
            self.ollama_port = v;
        }
        if let Some(v) = file.ollama.model {
            self.ollama_model = v;
        }
        if let Some(v) = file.ollama.launcher {
            self.ollama_launcher = v;
        }
        if let Some(v) = file.ollama.log {
            self.ollama_log = v;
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
        if let Some(text) = file.video.text {
            self.video.text = Some(text.into_workflow("video.text", None)?);
        }
        if let Some(picture) = file.video.picture {
            self.video.picture =
                Some(picture.into_workflow("video.picture", Some(SourceKind::Picture))?);
        }
        if let Some(extend) = file.video.extend {
            self.video.extend =
                Some(extend.into_workflow("video.extend", Some(SourceKind::Video))?);
        }
        self.video.generate_wait_secs = file.video.generate_wait_secs;
        self.video.comfy_args = file.video.comfy_args;
        if let Some(address) = file.daemon.address {
            self.daemon = Some(DaemonAddress::parse(&address, file.daemon.token)?);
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
        Ok(())
    }

    fn apply_env(&mut self) -> Result<(), SwapError> {
        if let Ok(v) = env::var("BLOOMERY_SWAP_ENGINE") {
            self.engine = EngineKind::parse(&v)?;
        }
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
        if let Ok(v) = env::var("BLOOMERY_SWAP_LLAMA_HOST") {
            self.llama_host = v;
        }
        if let Ok(v) = env::var("BLOOMERY_SWAP_LLAMA_PORT") {
            if let Ok(port) = v.parse() {
                self.llama_port = port;
            }
        }
        if let Ok(v) = env::var("BLOOMERY_SWAP_LLAMA_LAUNCHER") {
            self.llama_launcher = PathBuf::from(v);
        }
        if let Ok(v) = env::var("BLOOMERY_SWAP_OLLAMA_HOST") {
            self.ollama_host = v;
        }
        if let Ok(v) = env::var("BLOOMERY_SWAP_OLLAMA_PORT") {
            if let Ok(port) = v.parse() {
                self.ollama_port = port;
            }
        }
        if let Ok(v) = env::var("BLOOMERY_SWAP_OLLAMA_MODEL") {
            self.ollama_model = v;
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
        Ok(())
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
    engine: EngineSection,
    #[serde(default)]
    basalt: BasaltSection,
    #[serde(default)]
    llama: LlamaSection,
    #[serde(default)]
    ollama: OllamaSection,
    #[serde(default)]
    comfy: ComfySection,
    #[serde(default)]
    video: VideoSection,
    #[serde(default)]
    daemon: DaemonSection,
    #[serde(default)]
    swap: SwapSection,
}

#[derive(Debug, Default, Deserialize)]
struct DaemonSection {
    address: Option<String>,
    token: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct EngineSection {
    kind: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct BasaltSection {
    host: Option<String>,
    port: Option<u16>,
    launcher: Option<PathBuf>,
    log: Option<PathBuf>,
}

#[derive(Debug, Default, Deserialize)]
struct LlamaSection {
    host: Option<String>,
    port: Option<u16>,
    launcher: Option<PathBuf>,
    log: Option<PathBuf>,
    r#match: Option<String>,
    save_slots: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
struct OllamaSection {
    host: Option<String>,
    port: Option<u16>,
    model: Option<String>,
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
struct VideoSection {
    text: Option<VideoWorkflowSection>,
    picture: Option<VideoWorkflowSection>,
    extend: Option<VideoWorkflowSection>,
    generate_wait_secs: Option<u64>,
    #[serde(default)]
    comfy_args: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct VideoWorkflowSection {
    workflow: PathBuf,
    prompt_node_id: u32,
    image_node_id: Option<u32>,
    video_node_id: Option<u32>,
    sound: Option<SoundNodes>,
}

impl VideoWorkflowSection {
    fn into_workflow(
        self,
        table: &str,
        starts_from: Option<SourceKind>,
    ) -> Result<VideoWorkflow, SwapError> {
        let fail = |why: &str| Err(SwapError::Config(format!("[{table}] {why}")));
        let source_node_id = match (starts_from, self.image_node_id, self.video_node_id) {
            (Some(SourceKind::Picture), None, _) => {
                return fail("needs image_node_id, the node that loads the picture")
            }
            (Some(SourceKind::Video), _, None) => {
                return fail("needs video_node_id, the node that loads the video")
            }
            (None | Some(SourceKind::Video), Some(_), _) => {
                return fail("takes no image_node_id; put that workflow in [video.picture]")
            }
            (None | Some(SourceKind::Picture), _, Some(_)) => {
                return fail("takes no video_node_id; put that workflow in [video.extend]")
            }
            (_, image, video) => image.or(video),
        };
        if self.sound.is_some() && starts_from != Some(SourceKind::Video) {
            return fail("takes no sound table; only [video.extend] does");
        }
        Ok(VideoWorkflow {
            workflow: self.workflow,
            prompt_node_id: self.prompt_node_id,
            source_node_id,
            sound: self.sound,
        })
    }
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
