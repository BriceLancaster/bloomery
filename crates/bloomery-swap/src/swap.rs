use crate::config::SwapPolicy;
use crate::daemon::DaemonRelease;
use crate::error::SwapError;
use crate::host::Host;
use crate::slots::SavedSlot;
use crate::vram_gate::card_ready_after_occupant_stop;
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// Result of one successful swap.
#[derive(Debug, Clone)]
pub struct SwapOutcome {
    pub images: Vec<PathBuf>,
    pub restored_basalt: bool,
    /// llama-server conversation slots saved before the stop and restored
    /// after the start (`crate::slots`). 0 when slot saving is off.
    pub restored_slots: usize,
    /// Why slots were not all kept, when they were not: a save or restore
    /// that failed. The swap itself still succeeded.
    pub slot_note: Option<String>,
    /// bloomery agents saved to disk before the engine was stopped
    /// (`crate::daemon`). 0 when no daemon is configured.
    pub saved_agents: usize,
    /// Why agents were not all kept, when they were not. The swap itself
    /// still succeeded.
    pub agent_note: Option<String>,
}

/// What asking the daemon to save its agents came to.
#[derive(Default)]
struct Agents {
    saved: usize,
    note: Option<String>,
}

/// What the slot save left for the restore to do.
#[derive(Default)]
struct Slots {
    saved: Vec<SavedSlot>,
    note: Option<String>,
}

/// Run one exclusive Basalt -> ComfyUI -> Basalt handoff.
pub fn run_swap(
    host: &mut dyn Host,
    prompts: &[String],
    policy: &SwapPolicy,
) -> Result<SwapOutcome, SwapError> {
    if prompts.is_empty() {
        return Err(SwapError::NoPrompt);
    }

    let basalt_was_running = host.basalt_running()?;
    let mut started_comfy = false;
    let mut slots = Slots::default();
    let mut agents = Agents::default();
    let generate_result = generate_all(
        host,
        prompts,
        policy,
        basalt_was_running,
        &mut started_comfy,
        &mut slots,
        &mut agents,
    );
    let restore_result = restore(host, policy, basalt_was_running, started_comfy);
    let mut restored_slots = 0;
    if restore_result.is_ok() && !slots.saved.is_empty() {
        match host.restore_engine_slots(&slots.saved) {
            Ok(n) => restored_slots = n,
            Err(err) => slots.note = Some(format!("slot restore failed: {err}")),
        }
    }
    if restore_result.is_ok() {
        let _ = host.clear_restore_needed();
    }

    match (generate_result, restore_result) {
        (Ok(images), Ok(())) => Ok(SwapOutcome {
            images,
            restored_basalt: basalt_was_running,
            restored_slots,
            slot_note: slots.note,
            saved_agents: agents.saved,
            agent_note: agents.note,
        }),
        (Err(err), Ok(())) => Err(err),
        (Ok(images), Err(SwapError::ComfyConflict { .. })) => {
            Err(SwapError::ComfyConflict { images })
        }
        (Ok(_), Err(restore_err)) => Err(restore_err),
        (Err(err), Err(restore_err)) => Err(SwapError::Restore(format!(
            "{err}; restore also failed: {restore_err}"
        ))),
    }
}

fn generate_all(
    host: &mut dyn Host,
    prompts: &[String],
    policy: &SwapPolicy,
    basalt_was_running: bool,
    started_comfy: &mut bool,
    slots: &mut Slots,
    agents: &mut Agents,
) -> Result<Vec<PathBuf>, SwapError> {
    if host.aborted() {
        return Err(SwapError::Interrupted);
    }
    let occupied_before = if basalt_was_running {
        host.used_vram_bytes()
    } else {
        None
    };
    // One allowance covers the daemon's running reply and direct chats: both
    // are finishing at the same time.
    let deadline = Instant::now() + Duration::from_millis(policy.chat_wait_ms);
    // Before the drain, while the engine that holds the agents still runs.
    // Whether or not it runs: the daemon may hold a model of its own.
    *agents = save_agents(host, policy, deadline)?;
    if basalt_was_running {
        wait_for_chats(host, policy, deadline)?;
        if host.aborted() {
            return Err(SwapError::Interrupted);
        }
        host.note_restore_needed(false)?;
        // After the chats drained, so the slots hold their finished turns;
        // before the stop, which loses them. A failed save never blocks
        // the swap: without it the slots were lost anyway.
        match host.save_engine_slots() {
            Ok(saved) => slots.saved = saved,
            Err(err) => slots.note = Some(format!("slot save failed: {err}")),
        }
        host.stop_basalt()?;
    }
    wait_for_free_card(host, policy, true, occupied_before)?;
    if host.aborted() {
        return Err(SwapError::Interrupted);
    }
    let comfy_was_running = host.comfy_running()?;
    if !comfy_was_running {
        host.start_comfy()?;
        *started_comfy = true;
        if basalt_was_running {
            host.note_restore_needed(true)?;
        }
    }
    host.wait_comfy_ready()?;
    let mut images = Vec::new();
    for prompt in prompts {
        if host.aborted() {
            return Err(SwapError::Interrupted);
        }
        images.push(host.generate(prompt)?);
    }
    Ok(images)
}

fn restore(
    host: &mut dyn Host,
    policy: &SwapPolicy,
    basalt_was_running: bool,
    started_comfy: bool,
) -> Result<(), SwapError> {
    let mut stop_err = None;
    let mut wait_err = None;
    if started_comfy {
        let occupied_before = host.used_vram_bytes();
        if let Err(err) = host.stop_comfy() {
            stop_err = Some(err);
        }
        if let Err(err) = wait_for_free_card(host, policy, false, occupied_before) {
            wait_err = Some(err);
        }
    }
    if basalt_was_running {
        if host.comfy_running()? {
            return Err(SwapError::ComfyConflict { images: Vec::new() });
        }
        if let Err(err) = wait_for_free_card(host, policy, false, None) {
            wait_err = Some(err);
        }
        if host.comfy_running()? {
            return Err(SwapError::ComfyConflict { images: Vec::new() });
        }
        if host.basalt_running()? {
            return match stop_err {
                Some(err) => Err(err),
                None => Ok(()),
            };
        }
        if let Err(start_err) = host.start_basalt() {
            return Err(match stop_err {
                Some(stop) => {
                    SwapError::Restore(format!("{stop}; restore also failed: {start_err}"))
                }
                None => start_err,
            });
        }
    }
    if let Some(err) = stop_err {
        return Err(err);
    }
    match wait_err {
        Some(err) if !basalt_was_running => Err(err),
        _ => Ok(()),
    }
}

/// Has the daemon save its agents, waiting for a running reply until
/// `deadline`. A save that fails never blocks the swap: without it the
/// agents were lost anyway, and each of them says so on its next request.
fn save_agents(
    host: &mut dyn Host,
    policy: &SwapPolicy,
    deadline: Instant,
) -> Result<Agents, SwapError> {
    loop {
        if host.aborted() {
            return Err(SwapError::Interrupted);
        }
        let agents = match host.release_daemon() {
            Ok(DaemonRelease::Off) => Agents::default(),
            Ok(DaemonRelease::Done { saved, note }) => Agents { saved, note },
            Ok(DaemonRelease::Busy(_)) if Instant::now() < deadline => {
                host.sleep_ms(policy.poll_ms);
                continue;
            }
            Ok(DaemonRelease::Busy(with)) => Agents {
                saved: 0,
                note: Some(format!(
                    "agents were not saved: bloomery-daemon was still busy{} after {} s",
                    with.map_or(String::new(), |w| format!(" ({w})")),
                    policy.chat_wait_ms / 1000
                )),
            },
            Err(err) => Agents {
                saved: 0,
                note: Some(format!("agents were not saved: {err}")),
            },
        };
        return Ok(agents);
    }
}

fn wait_for_chats(
    host: &mut dyn Host,
    policy: &SwapPolicy,
    deadline: Instant,
) -> Result<(), SwapError> {
    loop {
        if host.aborted() {
            return Err(SwapError::Interrupted);
        }
        if !host.chats_in_flight() {
            return Ok(());
        }
        if Instant::now() >= deadline {
            return Ok(());
        }
        host.sleep_ms(policy.poll_ms);
    }
}

fn wait_for_free_card(
    host: &mut dyn Host,
    policy: &SwapPolicy,
    honor_abort: bool,
    occupied_before: Option<u64>,
) -> Result<(), SwapError> {
    let deadline = Instant::now() + Duration::from_millis(policy.vram_wait_ms);
    let mut saw_measured = false;
    loop {
        if honor_abort && host.aborted() {
            return Err(SwapError::Interrupted);
        }
        let used = host.used_vram_bytes();
        match card_ready_after_occupant_stop(
            used,
            host.own_vram_bytes(),
            policy.idle_limit_bytes,
            occupied_before,
        ) {
            Some(true) => return Ok(()),
            Some(false) => saw_measured = true,
            None => {}
        }
        if Instant::now() >= deadline {
            if !saw_measured {
                return Err(SwapError::UnmeasuredVram);
            }
            return Err(SwapError::VramTimeout {
                used,
                limit: policy.idle_limit_bytes,
            });
        }
        host.sleep_ms(policy.poll_ms);
    }
}
