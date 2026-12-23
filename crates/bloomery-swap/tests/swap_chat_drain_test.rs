use bloomery_swap::error::SwapError;
use bloomery_swap::host::Host;
use bloomery_swap::{run_swap, SwapPolicy};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

const MIB: u64 = 1024 * 1024;

struct FakeHost {
    events: Vec<String>,
    basalt_up: bool,
    comfy_up: bool,
    used: u64,
    busy_polls: Arc<AtomicU32>,
    polls_seen: u32,
}

impl FakeHost {
    fn with_basalt(busy_polls: u32) -> Self {
        Self {
            events: Vec::new(),
            basalt_up: true,
            comfy_up: false,
            used: 12 * 1024 * MIB,
            busy_polls: Arc::new(AtomicU32::new(busy_polls)),
            polls_seen: 0,
        }
    }
}

impl Host for FakeHost {
    fn basalt_running(&mut self) -> Result<bool, SwapError> {
        self.events.push("basalt_running".into());
        Ok(self.basalt_up)
    }

    fn stop_basalt(&mut self) -> Result<(), SwapError> {
        self.events.push("stop_basalt".into());
        self.basalt_up = false;
        self.used = 200 * MIB;
        Ok(())
    }

    fn start_basalt(&mut self) -> Result<(), SwapError> {
        self.events.push("start_basalt".into());
        self.basalt_up = true;
        self.used = 12 * 1024 * MIB;
        Ok(())
    }

    fn comfy_running(&mut self) -> Result<bool, SwapError> {
        self.events.push("comfy_running".into());
        Ok(self.comfy_up)
    }

    fn start_comfy(&mut self) -> Result<(), SwapError> {
        self.events.push("start_comfy".into());
        self.comfy_up = true;
        self.used = 10 * 1024 * MIB;
        Ok(())
    }

    fn stop_comfy(&mut self) -> Result<(), SwapError> {
        self.events.push("stop_comfy".into());
        self.comfy_up = false;
        self.used = 200 * MIB;
        Ok(())
    }

    fn wait_comfy_ready(&mut self) -> Result<(), SwapError> {
        Ok(())
    }

    fn generate(&mut self, _prompt: &str) -> Result<PathBuf, SwapError> {
        self.events.push("generate".into());
        Ok(PathBuf::from("/tmp/out.png"))
    }

    fn used_vram_bytes(&mut self) -> Option<u64> {
        Some(self.used)
    }

    fn own_vram_bytes(&mut self) -> Option<u64> {
        Some(0)
    }

    fn sleep_ms(&mut self, _ms: u64) {}

    fn aborted(&self) -> bool {
        false
    }

    fn chats_in_flight(&mut self) -> bool {
        self.events.push("chats_in_flight".into());
        self.polls_seen += 1;
        self.polls_seen <= self.busy_polls.load(Ordering::SeqCst)
    }
}

fn policy(chat_wait_ms: u64) -> SwapPolicy {
    SwapPolicy {
        idle_limit_bytes: 1024 * MIB,
        vram_wait_ms: 1_000,
        poll_ms: 1,
        chat_wait_ms,
    }
}

#[test]
fn waits_for_in_flight_chat_before_stopping_basalt() {
    let mut host = FakeHost::with_basalt(3);
    run_swap(&mut host, &["wait".into()], &policy(1_000)).expect("swap");
    let stop = host
        .events
        .iter()
        .position(|e| e == "stop_basalt")
        .expect("stopped");
    let busy = host.events[..stop]
        .iter()
        .filter(|e| *e == "chats_in_flight")
        .count();
    assert!(
        busy >= 4,
        "must poll until the in-flight chat finishes, saw {busy} polls"
    );
    assert!(host.basalt_up);
}

#[test]
fn stuck_chat_does_not_block_the_swap_forever() {
    let mut host = FakeHost::with_basalt(u32::MAX);
    run_swap(&mut host, &["stuck".into()], &policy(20)).expect("swap after bounded wait");
    assert!(
        host.events.iter().any(|e| e == "stop_basalt"),
        "bounded wait must still stop Basalt"
    );
    assert!(host.basalt_up);
}
