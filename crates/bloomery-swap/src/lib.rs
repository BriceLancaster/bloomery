// bloomery: an operating layer for local LLMs.
// Copyright (C) 2026 Brice Lancaster
//
// This program is free software: you can redistribute it and/or modify it
// under the terms of the GNU Affero General Public License, version 3, as
// published by the Free Software Foundation.

//! GPU occupant swap: hand the card from Basalt, llama.cpp, or Ollama to
//! ComfyUI and back.
//!
//! The supervisor lives in this crate so it can keep running after the
//! inference engine stops or unloads. Admission in the daemon is unchanged.

pub mod chats;
pub mod comfy;
pub mod config;
pub mod daemon;
pub mod error;
pub mod host;
pub mod http;
pub mod journal;
pub mod live;
pub mod lock;
mod loudness;
pub mod mcp;
mod mp4;
pub mod ollama;
pub mod proc;
pub mod recover;
pub mod slots;
pub mod swap;
pub mod video;
pub mod vram_gate;
pub mod workflow;

pub use config::{EngineKind, Media, SwapConfig, SwapPolicy};
pub use error::SwapError;
pub use host::Host;
pub use recover::{
    recover_abandoned, recover_abandoned_at, recover_abandoned_locked, restore_pending,
    start_stopped_engine,
};
pub use swap::{run_swap, SwapOutcome};
pub use vram_gate::{card_ready_after_occupant_stop, card_ready_for_next_occupant};
pub use workflow::prepare_api_prompt;
