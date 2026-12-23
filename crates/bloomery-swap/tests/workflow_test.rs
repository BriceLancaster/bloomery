use bloomery_swap::prepare_api_prompt;
use serde_json::Value;
use std::fs;
use std::path::PathBuf;

fn fixture() -> String {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen-image-2.1-turbo.json");
    fs::read_to_string(path).expect("workflow fixture")
}

#[test]
fn injects_caller_prompt_into_qwen_image_workflow() {
    let api = prepare_api_prompt(&fixture(), "a red bicycle on a wet street", 5)
        .expect("convert UI workflow");
    let node = api.get("5").expect("prompt node 5");
    assert_eq!(
        node.get("class_type").and_then(Value::as_str),
        Some("TextEncodeQwenImage21")
    );
    assert_eq!(
        node.pointer("/inputs/prompt").and_then(Value::as_str),
        Some("a red bicycle on a wet street")
    );
    assert_ne!(
        node.pointer("/inputs/prompt").and_then(Value::as_str),
        Some(
            "A cozy bookstore cafe on a rainy evening, warm lamplight glowing through the windows, a chalkboard sign by the door that reads \"OPEN LATE\", reflections on the wet cobblestone street, photorealistic"
        )
    );
}

#[test]
fn converted_workflow_keeps_save_prefix_and_links() {
    let api = prepare_api_prompt(&fixture(), "prompt", 5).expect("convert");
    assert_eq!(
        api.pointer("/13/inputs/filename_prefix")
            .and_then(Value::as_str),
        Some("qwen21/qwen")
    );
    assert_eq!(
        api.pointer("/13/class_type").and_then(Value::as_str),
        Some("SaveImage")
    );
    assert_eq!(
        api.pointer("/5/inputs/clip"),
        Some(&serde_json::json!(["2", 0]))
    );
    assert_eq!(
        api.pointer("/10/inputs/model"),
        Some(&serde_json::json!(["4", 0]))
    );
    assert_eq!(
        api.pointer("/6/inputs/noise_seed").and_then(Value::as_u64),
        Some(42)
    );
    assert!(api.pointer("/6/inputs/control_after_generate").is_none());
    assert!(api.get("14").is_none(), "MarkdownNote is not an API node");
}

#[test]
fn api_format_workflow_also_accepts_prompt_injection() {
    let api_in = serde_json::json!({
        "5": {
            "class_type": "TextEncodeQwenImage21",
            "inputs": {
                "clip": ["2", 0],
                "prompt": "old",
                "negative_prompt": "",
                "resolution": 1024
            }
        }
    });
    let api = prepare_api_prompt(&api_in.to_string(), "new prompt", 5).expect("inject");
    assert_eq!(
        api.pointer("/5/inputs/prompt").and_then(Value::as_str),
        Some("new prompt")
    );
}
