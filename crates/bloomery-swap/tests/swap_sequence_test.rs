use bloomery_swap::error::SwapError;
use bloomery_swap::host::Host;
use bloomery_swap::{run_swap, SwapPolicy};
use std::path::PathBuf;

const MIB: u64 = 1024 * 1024;

struct FakeHost {
    events: Vec<String>,
    basalt_up: bool,
    comfy_up: bool,
    used: u64,
    fail_generate: bool,
    abort_on_generate: bool,
    aborted: bool,
    polls_until_free: u32,
    polls: u32,
    desktop_used: u64,
}

impl FakeHost {
    fn with_basalt() -> Self {
        Self {
            events: Vec::new(),
            basalt_up: true,
            comfy_up: false,
            used: 12 * 1024 * MIB,
            fail_generate: false,
            abort_on_generate: false,
            aborted: false,
            polls_until_free: 2,
            polls: 0,
            desktop_used: 200 * MIB,
        }
    }

    fn without_basalt() -> Self {
        let mut host = Self::with_basalt();
        host.basalt_up = false;
        host.used = 200 * MIB;
        host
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
        self.polls = 0;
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
        self.polls = 0;
        Ok(())
    }

    fn wait_comfy_ready(&mut self) -> Result<(), SwapError> {
        self.events.push("wait_comfy_ready".into());
        Ok(())
    }

    fn generate(&mut self, prompt: &str) -> Result<PathBuf, SwapError> {
        self.events.push(format!("generate:{prompt}"));
        if self.abort_on_generate {
            self.aborted = true;
            return Err(SwapError::Interrupted);
        }
        if self.fail_generate {
            return Err(SwapError::Generate("boom".into()));
        }
        Ok(PathBuf::from(format!("/tmp/{prompt}.png")))
    }

    fn used_vram_bytes(&mut self) -> Option<u64> {
        self.events.push("used_vram".into());
        if !self.basalt_up && !self.comfy_up {
            self.polls += 1;
            if self.polls >= self.polls_until_free {
                self.used = self.desktop_used;
            }
        }
        Some(self.used)
    }

    fn own_vram_bytes(&mut self) -> Option<u64> {
        Some(0)
    }

    fn sleep_ms(&mut self, _ms: u64) {}

    fn aborted(&self) -> bool {
        self.aborted
    }
}

fn policy() -> SwapPolicy {
    SwapPolicy {
        idle_limit_bytes: 1024 * MIB,
        vram_wait_ms: 5_000,
        poll_ms: 1,
        chat_wait_ms: 50,
    }
}

fn names(events: &[String]) -> Vec<&str> {
    events
        .iter()
        .map(String::as_str)
        .filter(|e| *e != "used_vram")
        .collect()
}

#[test]
fn swap_stops_basalt_runs_comfy_and_restores_basalt() {
    let mut host = FakeHost::with_basalt();
    let outcome = run_swap(&mut host, &["a red bicycle".into()], &policy()).expect("swap");
    assert_eq!(
        outcome.images,
        vec![PathBuf::from("/tmp/a red bicycle.png")]
    );
    assert!(outcome.restored_basalt);
    assert_eq!(
        names(&host.events),
        vec![
            "basalt_running",
            "stop_basalt",
            "comfy_running",
            "start_comfy",
            "wait_comfy_ready",
            "generate:a red bicycle",
            "stop_comfy",
            "comfy_running",
            "comfy_running",
            "basalt_running",
            "start_basalt",
        ]
    );
    assert!(host.basalt_up);
    assert!(!host.comfy_up);
}

#[test]
fn several_prompts_share_one_handoff() {
    let mut host = FakeHost::with_basalt();
    let outcome = run_swap(&mut host, &["first".into(), "second".into()], &policy()).expect("swap");
    assert_eq!(
        outcome.images,
        vec![
            PathBuf::from("/tmp/first.png"),
            PathBuf::from("/tmp/second.png")
        ]
    );
    let starts = host.events.iter().filter(|e| *e == "start_comfy").count();
    let stops = host.events.iter().filter(|e| *e == "stop_comfy").count();
    assert_eq!(starts, 1);
    assert_eq!(stops, 1);
    assert!(host.events.iter().any(|e| e == "generate:first"));
    assert!(host.events.iter().any(|e| e == "generate:second"));
}

#[test]
fn does_not_start_basalt_when_it_was_not_running() {
    let mut host = FakeHost::without_basalt();
    let outcome = run_swap(&mut host, &["solo".into()], &policy()).expect("swap");
    assert!(!outcome.restored_basalt);
    assert!(!host.events.iter().any(|e| e == "stop_basalt"));
    assert!(!host.events.iter().any(|e| e == "start_basalt"));
    assert!(!host.basalt_up);
}

#[test]
fn waits_until_external_vram_is_released_before_starting_comfy() {
    let mut host = FakeHost::with_basalt();
    host.polls_until_free = 3;
    run_swap(&mut host, &["wait".into()], &policy()).expect("swap");
    let stop = host
        .events
        .iter()
        .position(|e| e == "stop_basalt")
        .expect("stopped");
    let start = host
        .events
        .iter()
        .position(|e| e == "start_comfy")
        .expect("started comfy");
    let vram_polls = host.events[stop..start]
        .iter()
        .filter(|e| *e == "used_vram")
        .count();
    assert!(
        vram_polls >= 3,
        "must poll until Basalt VRAM is released, saw {vram_polls}"
    );
}

#[test]
fn desktop_vram_after_basalt_release_does_not_block_comfy() {
    let mut host = FakeHost::with_basalt();
    host.desktop_used = 2_836_398_080;
    host.polls_until_free = 1;
    let policy = SwapPolicy {
        idle_limit_bytes: 1024 * MIB,
        vram_wait_ms: 1_000,
        poll_ms: 1,
        chat_wait_ms: 50,
    };
    run_swap(&mut host, &["desktop".into()], &policy).expect("desktop leftover must not block");
    assert!(host.events.iter().any(|e| e == "start_comfy"));
    assert!(host.basalt_up);
}

#[test]
fn basalt_still_holding_vram_does_not_start_comfy() {
    let mut host = FakeHost::with_basalt();
    host.polls_until_free = u32::MAX;
    let policy = SwapPolicy {
        idle_limit_bytes: 4096 * MIB,
        vram_wait_ms: 20,
        poll_ms: 1,
        chat_wait_ms: 50,
    };
    let err = run_swap(&mut host, &["held".into()], &policy).expect_err("Basalt still holds");
    match err {
        SwapError::VramTimeout { .. } => {}
        other => panic!("expected VRAM timeout, got {other}"),
    }
    assert!(!host.events.iter().any(|e| e == "start_comfy"));
    assert!(host.events.iter().any(|e| e == "start_basalt"));
    assert!(host.basalt_up);
}
