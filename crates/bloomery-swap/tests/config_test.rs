use bloomery_swap::config::EngineKind;
use bloomery_swap::SwapConfig;
use std::fs;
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
    assert_eq!(cfg.engine, EngineKind::Basalt);
    assert_eq!(cfg.engine_host(), "127.0.0.1");
    assert_eq!(cfg.engine_port(), 8081);
}

#[test]
fn llama_cpp_engine_is_selected_from_config_file() {
    let path = write_config(
        "llama",
        r#"
[engine]
kind = "llama.cpp"

[llama]
host = "127.0.0.1"
port = 8080
launcher = "/tmp/start-llama-server.sh"
log = "/tmp/llama-server.log"
match = "llama-server"
"#,
    );
    let cfg = SwapConfig::load(Some(&path)).expect("load llama.cpp config");
    assert_eq!(cfg.engine, EngineKind::LlamaCpp);
    assert_eq!(cfg.engine_host(), "127.0.0.1");
    assert_eq!(cfg.engine_port(), 8080);
    assert_eq!(
        cfg.llama_launcher,
        PathBuf::from("/tmp/start-llama-server.sh")
    );
    assert_eq!(cfg.llama_match, "llama-server");
    assert_eq!(cfg.basalt_port, 8081, "Basalt defaults stay in place");
    assert!(!cfg.llama_save_slots, "slot saving is off unless asked for");
}

#[test]
fn llama_slot_saving_is_turned_on_from_config_file() {
    let path = write_config(
        "llama-slots",
        r#"
[engine]
kind = "llama.cpp"

[llama]
save_slots = true
"#,
    );
    let cfg = SwapConfig::load(Some(&path)).expect("load llama.cpp config");
    assert!(cfg.llama_save_slots);
}

#[test]
fn ollama_engine_is_selected_from_config_file() {
    let path = write_config(
        "ollama",
        r#"
[engine]
kind = "ollama"

[ollama]
host = "127.0.0.1"
port = 11434
model = "llama3.2"
"#,
    );
    let cfg = SwapConfig::load(Some(&path)).expect("load ollama config");
    assert_eq!(cfg.engine, EngineKind::Ollama);
    assert_eq!(cfg.engine_host(), "127.0.0.1");
    assert_eq!(cfg.engine_port(), 11434);
    assert_eq!(cfg.ollama_model, "llama3.2");
}

#[test]
fn unknown_engine_kind_is_rejected() {
    let path = write_config(
        "bad-engine",
        r#"
[engine]
kind = "vllm"
"#,
    );
    let err = SwapConfig::load(Some(&path)).expect_err("unknown engine");
    let text = err.to_string();
    assert!(
        text.contains("llama.cpp") && text.contains("ollama") && text.contains("basalt"),
        "error should name the supported engines: {text}"
    );
}

fn write_config(tag: &str, body: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "bloomery-swap-config-{}-{}-{tag}.toml",
        std::process::id(),
        tag
    ));
    fs::write(&path, body).unwrap();
    path
}

#[test]
fn video_workflows_are_read_from_the_config_file() {
    let path = write_config(
        "video",
        r#"
[video]
generate_wait_secs = 700
comfy_args = ["--reserve-vram", "1"]

[video.text]
workflow = "/w/text.json"
prompt_node_id = 5

[video.picture]
workflow = "/w/picture.json"
prompt_node_id = 5
image_node_id = 6

[video.extend]
workflow = "/w/extend.json"
prompt_node_id = 5
video_node_id = 7

[video.extend.sound]
frames_node_id = 64
old_node_id = 72
new_node_id = 73
volume_node_id = 68
"#,
    );
    let cfg = SwapConfig::load(Some(&path)).expect("load video config");
    assert_eq!(cfg.video.generate_wait_secs, Some(700));
    assert_eq!(cfg.video.comfy_args, ["--reserve-vram", "1"]);
    assert_eq!(cfg.video.text.unwrap().source_node_id, None);
    assert_eq!(cfg.video.picture.unwrap().source_node_id, Some(6));
    let extend = cfg.video.extend.unwrap();
    assert_eq!(extend.source_node_id, Some(7));
    assert_eq!(extend.sound.unwrap().volume_node_id, 68);
    assert_eq!(cfg.generate_wait_secs, 600, "pictures keep their own limit");
    assert!(cfg.comfy_args.is_empty());
}

#[test]
fn a_video_workflow_with_the_wrong_source_node_is_rejected() {
    for (table, node, why) in [
        ("picture", "", "needs image_node_id"),
        ("picture", "video_node_id = 6", "needs image_node_id"),
        ("extend", "", "needs video_node_id"),
        ("extend", "image_node_id = 6", "needs video_node_id"),
        (
            "text",
            "image_node_id = 6",
            "put that workflow in [video.picture]",
        ),
        (
            "text",
            "video_node_id = 6",
            "put that workflow in [video.extend]",
        ),
        (
            "text",
            "sound = { frames_node_id = 1, old_node_id = 2, new_node_id = 3, volume_node_id = 4 }",
            "only [video.extend] does",
        ),
    ] {
        let path = write_config(
            "video-wrong-node",
            &format!("[video.{table}]\nworkflow = \"/w/p.json\"\nprompt_node_id = 5\n{node}\n"),
        );
        let err = SwapConfig::load(Some(&path)).expect_err(table).to_string();
        assert!(err.contains(why), "{table} {node}: {err}");
    }
}
