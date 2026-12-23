use bloomery_core::basalt::{parse_basalt_meta, write_test_pack};
use bloomery_core::geometry::kv_bytes_per_token;
use bloomery_core::gguf::{is_basalt_pack, parse_model_meta, GgufError};
use serde_json::json;

fn qwen4_kv() -> serde_json::Value {
    json!({
        "general.architecture": "qwen4exp",
        "qwen4exp.block_count": 40,
        "qwen4exp.attention.head_count": 16,
        "qwen4exp.attention.head_count_kv": 2,
        "qwen4exp.attention.key_length": 256,
        "qwen4exp.context_length": 1048576,
        "qwen4exp.full_attention_interval": 4
    })
}

#[test]
fn detects_basalt_magic_and_reads_gguf_kv() {
    let dir = std::env::temp_dir().join("bloomery-basalt-meta-test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("qwen4.basalt");
    write_test_pack(&path, &qwen4_kv()).unwrap();

    assert!(is_basalt_pack(&path));
    let meta = parse_basalt_meta(&path).expect("pack meta parses");
    assert_eq!(meta.arch, "qwen4exp");
    assert_eq!(meta.layers, 40);
    assert_eq!(meta.attention_layers, 10);
    assert_eq!(meta.kv_heads, 2);
    assert_eq!(meta.head_dim, 256);
    assert_eq!(meta.training_ctx, 1_048_576);
    assert_eq!(meta.weights_bytes, std::fs::metadata(&path).unwrap().len());

    let via_dispatch = parse_model_meta(&path).expect("dispatch reads the pack");
    assert_eq!(via_dispatch, meta);

    // The f16 formula still computes a number from the pack keys. Callers
    // that page a .basalt model must not use it: Basalt KV is measured.
    assert_ne!(kv_bytes_per_token(&meta), 0);
}

#[test]
fn rejects_a_file_that_is_not_a_pack() {
    let dir = std::env::temp_dir().join("bloomery-basalt-meta-bad");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("not.basalt");
    std::fs::write(&path, b"GGUF............").unwrap();
    assert!(!is_basalt_pack(&path));
    match parse_basalt_meta(&path) {
        Err(GgufError::Basalt(msg)) => assert!(
            msg.contains("BASALTMF") || msg.contains("truncated pack header"),
            "{msg}"
        ),
        other => panic!("expected Basalt error, got {other:?}"),
    }
}
