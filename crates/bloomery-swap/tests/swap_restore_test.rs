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
    fail_stop_comfy: bool,
    aborted: bool,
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
            fail_stop_comfy: false,
            aborted: false,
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
        if self.fail_stop_comfy {
            return Err(SwapError::Host(
                "ComfyUI processes still alive after SIGKILL: [1, 2]".into(),
            ));
        }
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
        self.aborted
    }
}

fn policy() -> SwapPolicy {
    SwapPolicy {
        idle_limit_bytes: 1024 * MIB,
        vram_wait_ms: 1_000,
        poll_ms: 1,
        chat_wait_ms: 50,
    }
}

#[test]
fn restores_basalt_when_generation_fails() {
    let mut host = FakeHost::with_basalt();
    host.fail_generate = true;
    let err = run_swap(&mut host, &["fail".into()], &policy()).expect_err("generate fails");
    match err {
        SwapError::Generate(_) => {}
        other => panic!("expected generate error, got {other}"),
    }
    assert!(host.events.iter().any(|e| e == "stop_comfy"));
    assert!(host.events.iter().any(|e| e == "start_basalt"));
    assert!(host.basalt_up);
    assert!(!host.comfy_up);
}

#[test]
fn restores_basalt_when_interrupted() {
    let mut host = FakeHost::with_basalt();
    host.abort_on_generate = true;
    let err = run_swap(&mut host, &["stop".into()], &policy()).expect_err("interrupted");
    match err {
        SwapError::Interrupted => {}
        other => panic!("expected interrupt, got {other}"),
    }
    assert!(host.events.iter().any(|e| e == "start_basalt"));
    assert!(host.basalt_up);
    assert!(!host.comfy_up);
}

#[test]
fn failed_generation_does_not_start_basalt_if_it_was_down() {
    let mut host = FakeHost::with_basalt();
    host.basalt_up = false;
    host.used = 200 * MIB;
    host.fail_generate = true;
    let _ = run_swap(&mut host, &["fail".into()], &policy()).expect_err("generate fails");
    assert!(!host.events.iter().any(|e| e == "start_basalt"));
    assert!(!host.basalt_up);
}

#[test]
fn unmeasured_vram_does_not_start_comfy() {
    struct Blind(FakeHost);
    impl Host for Blind {
        fn basalt_running(&mut self) -> Result<bool, SwapError> {
            self.0.basalt_running()
        }
        fn stop_basalt(&mut self) -> Result<(), SwapError> {
            self.0.stop_basalt()
        }
        fn start_basalt(&mut self) -> Result<(), SwapError> {
            self.0.start_basalt()
        }
        fn comfy_running(&mut self) -> Result<bool, SwapError> {
            self.0.comfy_running()
        }
        fn start_comfy(&mut self) -> Result<(), SwapError> {
            self.0.start_comfy()
        }
        fn stop_comfy(&mut self) -> Result<(), SwapError> {
            self.0.stop_comfy()
        }
        fn wait_comfy_ready(&mut self) -> Result<(), SwapError> {
            self.0.wait_comfy_ready()
        }
        fn generate(&mut self, prompt: &str) -> Result<PathBuf, SwapError> {
            self.0.generate(prompt)
        }
        fn used_vram_bytes(&mut self) -> Option<u64> {
            None
        }
        fn own_vram_bytes(&mut self) -> Option<u64> {
            Some(0)
        }
        fn sleep_ms(&mut self, ms: u64) {
            self.0.sleep_ms(ms)
        }
        fn aborted(&self) -> bool {
            self.0.aborted()
        }
    }

    let mut host = Blind(FakeHost::with_basalt());
    let err = run_swap(&mut host, &["x".into()], &policy()).expect_err("unmeasured");
    match err {
        SwapError::UnmeasuredVram | SwapError::VramTimeout { .. } => {}
        other => panic!("expected VRAM refusal, got {other}"),
    }
    assert!(!host.0.events.iter().any(|e| e == "start_comfy"));
    assert!(host.0.events.iter().any(|e| e == "start_basalt"));
    assert!(host.0.basalt_up);
}

#[test]
fn restores_basalt_when_stopping_comfy_reports_an_error() {
    let mut host = FakeHost::with_basalt();
    host.fail_stop_comfy = true;
    let err = run_swap(&mut host, &["done".into()], &policy()).expect_err("stop error");
    match err {
        SwapError::Host(_) => {}
        other => panic!("expected stop error, got {other}"),
    }
    assert!(host.events.iter().any(|e| e == "stop_comfy"));
    assert!(
        host.events.iter().any(|e| e == "start_basalt"),
        "Basalt must be restored even if stopping ComfyUI reports an error"
    );
    assert!(host.basalt_up);
}
