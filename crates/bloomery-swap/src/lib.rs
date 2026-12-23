// bloomery: an operating layer for local LLMs.
// Copyright (C) 2026 Brice Lancaster
//
// This program is free software: you can redistribute it and/or modify it
// under the terms of the GNU Affero General Public License, version 3, as
// published by the Free Software Foundation.

//! GPU occupant swap: hand the card from Basalt to ComfyUI and back.
//!
//! The supervisor lives in this crate so it can keep running after Basalt
//! stops. Admission in the daemon is unchanged.

pub mod comfy;
pub mod config;
pub mod error;
pub mod host;
pub mod http;
pub mod live;
pub mod lock;
pub mod mcp;
pub mod proc;
pub mod swap;
pub mod vram_gate;
pub mod workflow;

pub use config::{SwapConfig, SwapPolicy};
pub use error::SwapError;
pub use host::Host;
pub use swap::{run_swap, SwapOutcome};
pub use vram_gate::{card_ready_after_occupant_stop, card_ready_for_next_occupant};
pub use workflow::prepare_api_prompt;
