use crate::error::SwapError;
use std::path::PathBuf;

/// Machine operations the supervisor needs. Tests inject a fake.
pub trait Host {
    fn basalt_running(&mut self) -> Result<bool, SwapError>;
    fn stop_basalt(&mut self) -> Result<(), SwapError>;
    fn start_basalt(&mut self) -> Result<(), SwapError>;
    fn comfy_running(&mut self) -> Result<bool, SwapError>;
    fn start_comfy(&mut self) -> Result<(), SwapError>;
    fn stop_comfy(&mut self) -> Result<(), SwapError>;
    fn wait_comfy_ready(&mut self) -> Result<(), SwapError>;
    fn generate(&mut self, prompt: &str) -> Result<PathBuf, SwapError>;
    fn used_vram_bytes(&mut self) -> Option<u64>;
    fn own_vram_bytes(&mut self) -> Option<u64>;
    fn sleep_ms(&mut self, ms: u64);
    fn aborted(&self) -> bool;
}
