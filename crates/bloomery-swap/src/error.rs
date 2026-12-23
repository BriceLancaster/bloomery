use std::fmt;
use std::path::PathBuf;

/// Named failures from the swap supervisor, workflow conversion, or host.
#[derive(Debug)]
pub enum SwapError {
    Busy,
    NoPrompt,
    Interrupted,
    UnmeasuredVram,
    VramTimeout { used: Option<u64>, limit: u64 },
    Workflow(String),
    Host(String),
    Generate(String),
    Restore(String),
    Config(String),
    Io(String),
    ImageMissing(PathBuf),
    ComfyConflict { images: Vec<PathBuf> },
}

impl fmt::Display for SwapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Busy => write!(f, "another GPU swap is already running"),
            Self::NoPrompt => write!(f, "at least one --prompt is required"),
            Self::Interrupted => write!(f, "swap interrupted"),
            Self::UnmeasuredVram => {
                write!(
                    f,
                    "VRAM sample is unmeasured; refusing to start the next occupant"
                )
            }
            Self::VramTimeout { used, limit } => write!(
                f,
                "VRAM still held after wait: used {used:?} bytes, idle limit {limit} bytes"
            ),
            Self::Workflow(msg)
            | Self::Host(msg)
            | Self::Generate(msg)
            | Self::Restore(msg)
            | Self::Config(msg)
            | Self::Io(msg) => write!(f, "{msg}"),
            Self::ImageMissing(path) => write!(f, "generated image missing: {}", path.display()),
            Self::ComfyConflict { .. } => write!(
                f,
                "ComfyUI is still running and holding the GPU; the inference engine was not restored. Close ComfyUI and the engine will be restored."
            ),
        }
    }
}

impl std::error::Error for SwapError {}
