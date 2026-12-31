use crate::daemon::DaemonRelease;
use crate::error::SwapError;
use crate::slots::SavedSlot;
use std::path::PathBuf;

/// Machine operations the supervisor needs. Tests inject a fake.
///
/// "Basalt" in these names is the configured engine, whichever it is: the
/// tool swapped only Basalt when they were given.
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

    /// True while the engine still has an accepted chat or other client
    /// connection. The default is idle so unit-test fakes stay simple.
    fn chats_in_flight(&mut self) -> bool {
        false
    }

    /// Ask bloomery-daemon to save its agents and give the GPU up
    /// (`crate::daemon`). The default is no daemon, so unit-test fakes stay
    /// simple.
    fn release_daemon(&mut self) -> Result<DaemonRelease, SwapError> {
        Ok(DaemonRelease::Off)
    }

    /// Record that this swap owes an engine restore if it dies. `started_comfy`
    /// is updated after ComfyUI is launched so a crash recovery can stop it.
    fn note_restore_needed(&mut self, _started_comfy: bool) -> Result<(), SwapError> {
        Ok(())
    }

    /// Drop the restore obligation after the engine is back, or when none was owed.
    fn clear_restore_needed(&mut self) -> Result<(), SwapError> {
        Ok(())
    }

    /// Save the engine's conversation slots just before it is stopped, and
    /// say which were saved (`crate::slots`). The default saves nothing:
    /// only llama-server has slots, and only when the config asks.
    fn save_engine_slots(&mut self) -> Result<Vec<SavedSlot>, SwapError> {
        Ok(Vec::new())
    }

    /// Put `saved` back once the engine is running again; returns how many
    /// came back.
    fn restore_engine_slots(&mut self, _saved: &[SavedSlot]) -> Result<usize, SwapError> {
        Ok(0)
    }
}
