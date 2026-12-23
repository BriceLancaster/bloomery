use bloomery_swap::SwapConfig;
use std::path::PathBuf;

#[test]
fn defaults_match_brice_linux_pc() {
    let cfg = SwapConfig::default();
    assert_eq!(cfg.basalt_port, 8081);
    assert_eq!(cfg.comfy_port, 8188);
    assert_eq!(
        cfg.basalt_launcher,
        PathBuf::from("/home/brice/run-qwen4-basalt-64k.sh")
    );
    assert_eq!(cfg.basalt_log, PathBuf::from("/tmp/qwen4-basalt-64k.log"));
    assert_eq!(cfg.comfy_dir, PathBuf::from("/home/brice/AI/ComfyUI"));
    assert_eq!(
        cfg.comfy_python,
        PathBuf::from("/home/brice/AI/ComfyUI/venv/bin/python")
    );
    assert_eq!(
        cfg.comfy_workflow,
        PathBuf::from("/home/brice/AI/ComfyUI/user/default/workflows/qwen-image-2.1-turbo.json")
    );
    assert_eq!(cfg.prompt_node_id, 5);
    assert_eq!(cfg.idle_vram_mib, 4096);
}
