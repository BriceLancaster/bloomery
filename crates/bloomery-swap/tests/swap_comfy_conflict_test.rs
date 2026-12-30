use bloomery_swap::config::Media;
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
}

impl FakeHost {
    fn basalt_and_user_comfy() -> Self {
        Self {
            events: Vec::new(),
            basalt_up: true,
            comfy_up: true,
            used: 12 * 1024 * MIB,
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
        Ok(())
    }

    fn stop_comfy(&mut self) -> Result<(), SwapError> {
        self.events.push("stop_comfy".into());
        self.comfy_up = false;
        self.used = 200 * MIB;
        Ok(())
    }

    fn wait_comfy_ready(&mut self) -> Result<(), SwapError> {
        self.events.push("wait_comfy_ready".into());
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
fn does_not_restart_basalt_while_user_comfy_holds_the_gpu() {
    let mut host = FakeHost::basalt_and_user_comfy();
    let err = run_swap(&mut host, &["keep comfy".into()], &policy()).expect_err("conflict");
    match &err {
        SwapError::ComfyConflict { images } => {
            assert_eq!(images, &vec![PathBuf::from("/tmp/out.png")]);
        }
        other => panic!("expected ComfyUI conflict, got {other}"),
    }
    assert!(
        !host.events.iter().any(|e| e == "start_comfy"),
        "must reuse the ComfyUI the user already opened"
    );
    assert!(
        !host.events.iter().any(|e| e == "stop_comfy"),
        "must not kill a ComfyUI the user opened"
    );
    assert!(
        !host.events.iter().any(|e| e == "start_basalt"),
        "must not start Basalt while ComfyUI still holds the GPU"
    );
    assert!(!host.basalt_up);
    assert!(host.comfy_up);
    let text = err.to_string();
    assert!(
        text.contains("ComfyUI is still running"),
        "conflict must be reported clearly: {text}"
    );
    assert!(
        text.contains("the inference engine was not restored"),
        "conflict must say the engine was not restored: {text}"
    );
    assert!(
        text.contains("Close ComfyUI and the engine will be restored"),
        "conflict must say the engine returns after ComfyUI closes: {text}"
    );
    assert!(
        !text.contains("Basalt was not restarted"),
        "conflict must not name only Basalt: {text}"
    );
    let mcp = bloomery_swap::mcp::error_result(Media::Picture, &err);
    assert_eq!(mcp["isError"], true);
    let body = mcp["content"][0]["text"].as_str().expect("mcp text");
    assert!(
        body.contains("ComfyUI is still running"),
        "MCP must keep the conflict report: {body}"
    );
    assert!(
        body.contains("the inference engine was not restored"),
        "MCP conflict must say the engine was not restored: {body}"
    );
    assert!(
        body.contains("/tmp/out.png"),
        "MCP must still return the generated image path: {body}"
    );
}
