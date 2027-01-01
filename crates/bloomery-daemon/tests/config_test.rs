use bloomery_daemon::config::{load_config, EnvelopeLens, MemoryConfig};

fn write_temp_toml(name: &str, contents: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join("bloomery-daemon-config-test");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, contents).unwrap();
    path
}

#[test]
fn minimal_toml_fills_defaults() {
    let toml = r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = false, python = "python3" }

[models]
llama = "/models/llama.gguf"
"#;
    let path = write_temp_toml("minimal.toml", toml);
    let config = load_config(&path).unwrap();

    assert_eq!(config.port, 9000);
    assert_eq!(
        config.data_dir,
        std::path::PathBuf::from("/tmp/bloomery-daemon-test-data")
    );
    assert_eq!(
        config.models.get("llama").unwrap().path(),
        std::path::Path::new("/models/llama.gguf")
    );
    assert_eq!(config.tier.name, "enthusiast-16gb");
    assert!(!config.tier.emulated);
    assert!(!config.assay.enabled);
    assert_eq!(config.assay.python, "python3");

    // Defaults fill in for everything the minimal TOML didn't specify.
    assert_eq!(config.overhead_mib, 1024);
    assert_eq!(config.image_ram_mib, 2048);
    assert_eq!(config.kept_chats, 4);
    assert_eq!(config.agent_keep_days, 30);
    assert!(config.unload_idle_models);
    assert!(!config.models["llama"].pinned());
    assert_eq!(config.default_priority, 100);
    assert_eq!(config.default_budget_tokens, 200_000);
    assert!(!config.allow_unprofiled);
    assert_eq!(config.time_share_quantum_secs, 30);

    // Task 5's task surface is dark by default, and its exec bounds default
    // to the numbers named in the Task 5 brief.
    assert!(!config.tasks_enabled);
    assert_eq!(config.read_cap_bytes, 262_144);
    assert_eq!(config.find_result_cap, 100);
    assert_eq!(config.run_output_cap_bytes, 65_536);
    assert_eq!(config.run_timeout_secs, 120);

    // A config that omits `assay.probe_timeout_secs` keeps today's 600s
    // behavior byte-for-byte.
    assert_eq!(config.assay.probe_timeout_secs, 600);
}

/// An operator raising the timeout for a slow, partially-offloaded model
/// (the measured motivation: a qwen3.8-27b Q3 at ~15.5 tok/s projects a
/// `--quick` probe at ~25-30 min) must have that value parse and stick.
#[test]
fn explicit_probe_timeout_secs_parses() {
    let toml = r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = true, python = "python3", probe_timeout_secs = 1800 }

[models]
llama = "/models/llama.gguf"
"#;
    let path = write_temp_toml("probe-timeout.toml", toml);
    let config = load_config(&path).unwrap();
    assert_eq!(config.assay.probe_timeout_secs, 1800);
}

#[test]
fn omitted_port_defaults_to_8181() {
    let toml = r#"
data_dir = "/tmp/bloomery-daemon-test-data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = false, python = "python3" }

[models]
llama = "/models/llama.gguf"
"#;
    let path = write_temp_toml("no-port.toml", toml);
    let config = load_config(&path).unwrap();
    assert_eq!(config.port, 8181);
}

#[test]
fn omitted_assay_python_defaults_to_python3() {
    let toml = r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = true }

[models]
llama = "/models/llama.gguf"
"#;
    let path = write_temp_toml("assay-defaults.toml", toml);
    let config = load_config(&path).unwrap();
    assert!(config.assay.enabled);
    assert_eq!(config.assay.python, "python3");
}

/// A `models` table is not defaultable — an empty daemon config with no
/// models is not a legal boot state. The error must name the missing field
/// so an operator staring at a startup failure knows exactly what to add.
#[test]
fn missing_models_table_is_named_error() {
    let toml = r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = false, python = "python3" }
"#;
    let path = write_temp_toml("missing-models.toml", toml);
    let err = load_config(&path).unwrap_err();
    assert!(
        err.contains("models"),
        "error should name the missing field: {err}"
    );
}

/// A bare string entry in the models table parses as a ModelSpec::Path
/// variant, with all accessors returning the path and None for the tuning
/// fields.
#[test]
fn bare_string_model_entry_parses() {
    let toml = r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = false, python = "python3" }

[models]
"qwen3:14b" = "/mnt/extra/models/qwen3-14b.gguf"
"#;
    let path = write_temp_toml("bare-string-model.toml", toml);
    let config = load_config(&path).unwrap();

    assert_eq!(config.models.len(), 1);
    let model = config.models.get("qwen3:14b").unwrap();
    assert_eq!(
        model.path(),
        std::path::Path::new("/mnt/extra/models/qwen3-14b.gguf")
    );
    assert_eq!(model.n_gpu_layers(), None);
    assert_eq!(model.weights_vram_mib(), None);
    assert!(
        !model.think_preseed(),
        "a bare path entry must default think_preseed to false"
    );
}

/// A table entry with path, n_gpu_layers, and weights_vram_mib parses and
/// all accessors return the configured values.
#[test]
fn tuned_model_entry_with_all_fields_parses() {
    let toml = r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = false, python = "python3" }

[models."qwen3.8:27b"]
path = "/mnt/extra/models/qwen3.8-27b.gguf"
n_gpu_layers = 28
weights_vram_mib = 11264
"#;
    let path = write_temp_toml("tuned-model-full.toml", toml);
    let config = load_config(&path).unwrap();

    assert_eq!(config.models.len(), 1);
    let model = config.models.get("qwen3.8:27b").unwrap();
    assert_eq!(
        model.path(),
        std::path::Path::new("/mnt/extra/models/qwen3.8-27b.gguf")
    );
    assert_eq!(model.n_gpu_layers(), Some(28));
    assert_eq!(model.weights_vram_mib(), Some(11264));
}

/// A table entry with only a path (omitting optional tuning fields) parses,
/// and the tuning accessors return None.
#[test]
fn tuned_model_entry_with_only_path_parses() {
    let toml = r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = false, python = "python3" }

[models."qwen3:14b"]
path = "/mnt/extra/models/qwen3-14b.gguf"
"#;
    let path = write_temp_toml("tuned-model-minimal.toml", toml);
    let config = load_config(&path).unwrap();

    assert_eq!(config.models.len(), 1);
    let model = config.models.get("qwen3:14b").unwrap();
    assert_eq!(
        model.path(),
        std::path::Path::new("/mnt/extra/models/qwen3-14b.gguf")
    );
    assert_eq!(model.n_gpu_layers(), None);
    assert_eq!(model.weights_vram_mib(), None);
    assert!(
        !model.think_preseed(),
        "a table entry that omits think_preseed must default to false"
    );
}

/// A table entry with `think_preseed = true` parses, and the accessor
/// reflects it (protocol §10, Amendment 2 — the envelope-v2 lens is an
/// explicit per-model operator choice).
#[test]
fn think_preseed_true_parses() {
    let toml = r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = false, python = "python3" }

[models."qwen3.8:27b"]
path = "/mnt/extra/models/qwen3.8-27b.gguf"
think_preseed = true
"#;
    let path = write_temp_toml("think-preseed-true.toml", toml);
    let config = load_config(&path).unwrap();

    let model = config.models.get("qwen3.8:27b").unwrap();
    assert!(model.think_preseed());
}

/// A config mixing both bare-string and table-entry model shapes parses
/// correctly.
#[test]
fn mixed_model_entries_parse() {
    let toml = r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = false, python = "python3" }

[models]
"qwen3:14b" = "/mnt/extra/models/qwen3-14b.gguf"

[models."qwen3.8:27b"]
path = "/mnt/extra/models/qwen3.8-27b.gguf"
n_gpu_layers = 28
weights_vram_mib = 11264
"#;
    let path = write_temp_toml("mixed-models.toml", toml);
    let config = load_config(&path).unwrap();

    assert_eq!(config.models.len(), 2);

    let model1 = config.models.get("qwen3:14b").unwrap();
    assert_eq!(
        model1.path(),
        std::path::Path::new("/mnt/extra/models/qwen3-14b.gguf")
    );
    assert_eq!(model1.n_gpu_layers(), None);
    assert_eq!(model1.weights_vram_mib(), None);

    let model2 = config.models.get("qwen3.8:27b").unwrap();
    assert_eq!(
        model2.path(),
        std::path::Path::new("/mnt/extra/models/qwen3.8-27b.gguf")
    );
    assert_eq!(model2.n_gpu_layers(), Some(28));
    assert_eq!(model2.weights_vram_mib(), Some(11264));
}

/// The design spec §2 example block parses character-for-character, verbatim from
/// docs/superpowers/specs/2026-08-15-partial-offload-capability-window-design.md
/// lines 31-41, including comments, ellipsis characters, and exact path spellings.
#[test]
fn spec_section_2_example_parses() {
    let toml = r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = false, python = "python3" }

[models]
# today's shape — unchanged, still valid
"qwen3:14b" = "/mnt/extra/ollama-models/blobs/sha256-…"

# new shape — per-model tuning
[models."qwen3.8:27b"]
path = "/mnt/extra/ollama-models/blobs/sha256-f5f1dd89…"
n_gpu_layers = 28          # optional; omitted = full offload
weights_vram_mib = 11264   # optional; omitted = charge full weights
"#;
    let path = write_temp_toml("spec-example.toml", toml);
    let config = load_config(&path).unwrap();

    assert_eq!(config.models.len(), 2);

    let model1 = config.models.get("qwen3:14b").unwrap();
    assert_eq!(
        model1.path(),
        std::path::Path::new("/mnt/extra/ollama-models/blobs/sha256-…")
    );
    assert_eq!(model1.n_gpu_layers(), None);
    assert_eq!(model1.weights_vram_mib(), None);

    let model2 = config.models.get("qwen3.8:27b").unwrap();
    assert_eq!(
        model2.path(),
        std::path::Path::new("/mnt/extra/ollama-models/blobs/sha256-f5f1dd89…")
    );
    assert_eq!(model2.n_gpu_layers(), Some(28));
    assert_eq!(model2.weights_vram_mib(), Some(11264));
}

/// A table entry missing the required `path` field fails to parse (serde
/// untagged requires a distinguishing field per variant).
#[test]
fn table_entry_without_path_fails() {
    let toml = r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = false, python = "python3" }

[models."invalid-model"]
n_gpu_layers = 5
"#;
    let path = write_temp_toml("missing-path.toml", toml);
    let err = load_config(&path).unwrap_err();
    assert!(
        err.contains("path") || err.contains("data"),
        "error should indicate missing path field: {err}"
    );
}

// ---------------------------------------------------------------------------
// Protocol §11 (Amendment 3): the `envelope` enum + `kv_per_token_bytes`.
// ---------------------------------------------------------------------------

fn envelope_toml(envelope: &str) -> String {
    format!(
        r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = {{ name = "enthusiast-16gb", emulated = false }}
assay = {{ enabled = false, python = "python3" }}

[models."qwen3.8:27b"]
path = "/mnt/extra/models/qwen3.8-27b.gguf"
envelope = "{envelope}"
"#
    )
}

/// Every envelope value parses and resolves to the matching
/// [`EnvelopeLens`] variant.
#[test]
fn envelope_parses_for_every_value() {
    for (raw, expected) in [
        ("v1", EnvelopeLens::V1),
        ("v2", EnvelopeLens::V2),
        ("v3", EnvelopeLens::V3),
        ("v4", EnvelopeLens::V4),
        ("v5", EnvelopeLens::V5),
        ("v6", EnvelopeLens::V6),
        ("v7", EnvelopeLens::V7),
    ] {
        let path = write_temp_toml(&format!("envelope-parses-{raw}.toml"), &envelope_toml(raw));
        let config = load_config(&path).unwrap_or_else(|e| panic!("envelope {raw:?}: {e}"));
        let model = config.models.get("qwen3.8:27b").unwrap();
        assert_eq!(
            model.envelope_lens().unwrap(),
            expected,
            "envelope = {raw:?} must resolve to {expected:?}"
        );
    }
}

/// An unrecognized `envelope` value is a named config error that lists the
/// valid set — never a silent fallback to a default. Caught at `load_config`
/// time (protocol §11: "validated at load"), not deferred to first use.
#[test]
fn unknown_envelope_value_is_a_named_error_mentioning_the_valid_set() {
    let path = write_temp_toml("envelope-bogus.toml", &envelope_toml("v99"));
    let err = load_config(&path).unwrap_err();
    assert!(
        err.contains("v99"),
        "error should name the bad value: {err}"
    );
    assert!(err.contains("v1"), "error should list the valid set: {err}");
    assert!(err.contains("v2"), "error should list the valid set: {err}");
    assert!(err.contains("v3"), "error should list the valid set: {err}");
    assert!(err.contains("v4"), "error should list the valid set: {err}");
}

/// The shipped `think_preseed = true` key is accepted as an alias for
/// `envelope = "v2"` when `envelope` itself is absent (protocol §11).
#[test]
fn think_preseed_true_alone_aliases_to_v2() {
    let toml = r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = false, python = "python3" }

[models."qwen3.8:27b"]
path = "/mnt/extra/models/qwen3.8-27b.gguf"
think_preseed = true
"#;
    let path = write_temp_toml("envelope-alias-v2.toml", toml);
    let config = load_config(&path).unwrap();
    let model = config.models.get("qwen3.8:27b").unwrap();
    assert_eq!(model.envelope_lens().unwrap(), EnvelopeLens::V2);
}

/// Absent `envelope` and absent/`false` `think_preseed` both resolve to
/// `V1` — byte-for-byte today's behavior for every existing config.
#[test]
fn absent_envelope_and_think_preseed_resolves_to_v1() {
    let path = write_temp_toml(
        "envelope-absent.toml",
        r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = false, python = "python3" }

[models."qwen3.8:27b"]
path = "/mnt/extra/models/qwen3.8-27b.gguf"
"#,
    );
    let config = load_config(&path).unwrap();
    let model = config.models.get("qwen3.8:27b").unwrap();
    assert_eq!(model.envelope_lens().unwrap(), EnvelopeLens::V1);

    // The bare-path shape resolves to V1 too — no tuning table at all.
    let bare_path = write_temp_toml(
        "envelope-bare-path.toml",
        r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = false, python = "python3" }

[models]
"qwen3:14b" = "/mnt/extra/models/qwen3-14b.gguf"
"#,
    );
    let config = load_config(&bare_path).unwrap();
    let model = config.models.get("qwen3:14b").unwrap();
    assert_eq!(model.envelope_lens().unwrap(), EnvelopeLens::V1);
}

/// `envelope`/`think_preseed` conflict combos are named config errors, never
/// a silent pick — the three disagreeing pairs protocol §11 names verbatim,
/// and the later lenses that carry the pre-seed too.
#[test]
fn conflicting_envelope_and_think_preseed_combos_are_named_errors() {
    let cases = [
        ("v1", true),  // think_preseed=true with envelope="v1"
        ("v2", false), // think_preseed=false with envelope="v2"
        ("v3", false), // think_preseed=false with envelope="v3"
        ("v4", false), // think_preseed=false with envelope="v4" (turn 4 §2)
        ("v5", false), // think_preseed=false with envelope="v5" (turn 6 §3.1)
        ("v6", true),  // think_preseed=true with envelope="v6" (protocol §12)
        ("v7", true),  // think_preseed=true with envelope="v7" (protocol §13)
    ];
    for (envelope, think_preseed) in cases {
        let toml = format!(
            r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = {{ name = "enthusiast-16gb", emulated = false }}
assay = {{ enabled = false, python = "python3" }}

[models."qwen3.8:27b"]
path = "/mnt/extra/models/qwen3.8-27b.gguf"
envelope = "{envelope}"
think_preseed = {think_preseed}
"#
        );
        let path = write_temp_toml(
            &format!("envelope-conflict-{envelope}-{think_preseed}.toml"),
            &toml,
        );
        let err = load_config(&path).unwrap_err();
        assert!(
            err.contains("envelope") && err.contains("think_preseed"),
            "envelope={envelope:?} think_preseed={think_preseed}: error must name both \
             conflicting keys: {err}"
        );
    }
}

/// Consistent (non-conflicting) pairs are never errors: `envelope = "v3"`
/// with `think_preseed = true` is fine (v3 implies the pre-seed v2 already
/// requires), and `envelope = "v1"` with `think_preseed` absent/`false` is
/// fine too.
#[test]
fn consistent_envelope_and_think_preseed_combos_parse() {
    let toml = r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = false, python = "python3" }

[models."qwen3.8:27b"]
path = "/mnt/extra/models/qwen3.8-27b.gguf"
envelope = "v3"
think_preseed = true
"#;
    let path = write_temp_toml("envelope-consistent-v3-true.toml", toml);
    let config = load_config(&path).unwrap();
    assert_eq!(
        config
            .models
            .get("qwen3.8:27b")
            .unwrap()
            .envelope_lens()
            .unwrap(),
        EnvelopeLens::V3
    );
}

/// `EnvelopeLens::lens_name` returns the exact pinned strings protocol
/// §10/§11 (and turn 4's spec §2, for v4) name.
#[test]
fn envelope_lens_names_are_pinned() {
    assert_eq!(EnvelopeLens::V1.lens_name(), "bloomery-task-envelope-v1");
    assert_eq!(EnvelopeLens::V2.lens_name(), "bloomery-task-envelope-v2");
    assert_eq!(EnvelopeLens::V3.lens_name(), "bloomery-task-envelope-v3");
    assert_eq!(EnvelopeLens::V4.lens_name(), "bloomery-task-envelope-v4");
}

/// envelope-v4 is v3 plus the grant line (turn-4 spec §2: "`think_preseed`
/// as v3"), so it inherits both of v3's generation-side behaviors — the
/// pre-seed and the `</action>` stop — and adds the rendered grant line
/// that is v4's whole content.
#[test]
fn envelope_v4_inherits_v3s_preseed_and_action_stop_and_adds_the_grant_line() {
    assert!(
        EnvelopeLens::V4.think_preseed(),
        "v4 keeps v2/v3's think pre-seed"
    );
    assert!(
        EnvelopeLens::V4.action_stop(),
        "v4 keeps v3's </action> stop sequence"
    );
    assert!(
        EnvelopeLens::V4.grant_line(),
        "v4 is the only lens that renders the grant line"
    );
    for earlier in [EnvelopeLens::V1, EnvelopeLens::V2, EnvelopeLens::V3] {
        assert!(
            !earlier.grant_line(),
            "{earlier:?} must not render the grant line — v1/v2/v3 are byte-frozen"
        );
    }
}

/// `envelope = "v4"` with `think_preseed = true` is consistent (v4 implies
/// the pre-seed), exactly as `"v3"` with `true` already was.
#[test]
fn envelope_v4_with_think_preseed_true_parses() {
    let toml = r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = false, python = "python3" }

[models."qwen3.8:27b"]
path = "/mnt/extra/models/qwen3.8-27b.gguf"
envelope = "v4"
think_preseed = true
"#;
    let path = write_temp_toml("envelope-consistent-v4-true.toml", toml);
    let config = load_config(&path).unwrap();
    assert_eq!(
        config
            .models
            .get("qwen3.8:27b")
            .unwrap()
            .envelope_lens()
            .unwrap(),
        EnvelopeLens::V4
    );
}

/// `kv_per_token_bytes` parses when present, and is `None` when absent
/// (spec §10 addendum).
#[test]
fn kv_per_token_bytes_parses_and_defaults_to_none() {
    let toml = r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = false, python = "python3" }

[models."qwen3.8:27b"]
path = "/mnt/extra/models/qwen3.8-27b.gguf"
kv_per_token_bytes = 67109
"#;
    let path = write_temp_toml("kv-per-token-bytes.toml", toml);
    let config = load_config(&path).unwrap();
    let model = config.models.get("qwen3.8:27b").unwrap();
    assert_eq!(model.kv_per_token_bytes(), Some(67109));

    let absent_toml = r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = false, python = "python3" }

[models."qwen3.8:27b"]
path = "/mnt/extra/models/qwen3.8-27b.gguf"
"#;
    let absent_path = write_temp_toml("kv-per-token-bytes-absent.toml", absent_toml);
    let config = load_config(&absent_path).unwrap();
    let model = config.models.get("qwen3.8:27b").unwrap();
    assert_eq!(model.kv_per_token_bytes(), None);

    // The bare-path shape has no tuning fields at all.
    let bare_toml = r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = false, python = "python3" }

[models]
"qwen3:14b" = "/mnt/extra/models/qwen3-14b.gguf"
"#;
    let bare_path = write_temp_toml("kv-per-token-bytes-bare.toml", bare_toml);
    let config = load_config(&bare_path).unwrap();
    let model = config.models.get("qwen3:14b").unwrap();
    assert_eq!(model.kv_per_token_bytes(), None);
}

// ---------------------------------------------------------------------------
// `g5_probe` (docs/superpowers/evidence/2026-08-16-g5-protocol.md §1: "opt-in
// via `g5_probe = true` ... absent = false")
// ---------------------------------------------------------------------------

/// `g5_probe = true` parses and the accessor reflects it.
#[test]
fn g5_probe_true_parses() {
    let toml = r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = false, python = "python3" }

[models."qwen3.8:27b"]
path = "/mnt/extra/models/qwen3.8-27b.gguf"
g5_probe = true
"#;
    let path = write_temp_toml("g5-probe-true.toml", toml);
    let config = load_config(&path).unwrap();
    let model = config.models.get("qwen3.8:27b").unwrap();
    assert!(model.g5_probe());
}

/// A table entry that omits `g5_probe` defaults to `false`, and the
/// bare-path shape (which cannot express any opt-in) is `false` too.
#[test]
fn g5_probe_absent_defaults_to_false_for_both_shapes() {
    let toml = r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = false, python = "python3" }

[models]
"qwen3:14b" = "/mnt/extra/models/qwen3-14b.gguf"

[models."qwen3.8:27b"]
path = "/mnt/extra/models/qwen3.8-27b.gguf"
"#;
    let path = write_temp_toml("g5-probe-absent.toml", toml);
    let config = load_config(&path).unwrap();
    assert!(!config.models.get("qwen3:14b").unwrap().g5_probe());
    assert!(!config.models.get("qwen3.8:27b").unwrap().g5_probe());
}

// ---------------------------------------------------------------------------
// `[memory] refalsify`
// (docs/superpowers/specs/2026-08-27-refalsify-on-exact-design.md §5 as
// amended 2026-08-28: default flipped to `true` by operator ruling on the
// refalsify-battery-v2 findings — G1 token-preservation exact, G2 injection
// 50=50, probe cost sub-noise. Read only when `enabled` is true.)
// ---------------------------------------------------------------------------

/// Absent → `true` under an enabled organ (the 2026-08-28 default-flip
/// ruling: battery-v2 measured refalsify-on preserving the repeat benefit
/// exactly, so probing is what an enabled organ does unless the operator
/// opts out), and the explicit opt-out parses. The whole-`Config` fixture
/// mirrors the existing `[memory]` parse tests in `src/config.rs`, routed
/// through `load_config`'s file-reading path the way this file's other
/// cases are.
#[test]
fn memory_refalsify_defaults_true_and_parses_false() {
    let absent = r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = false, python = "python3" }

[models]
llama = "/models/llama.gguf"

[memory]
enabled = true
"#;
    let path = write_temp_toml("memory-refalsify-absent.toml", absent);
    let config = load_config(&path).unwrap();
    assert!(config.memory.enabled);
    assert!(config.memory.refalsify);
    assert!(MemoryConfig::default().refalsify);

    let opted_out = r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = false, python = "python3" }

[models]
llama = "/models/llama.gguf"

[memory]
enabled = true
refalsify = false
"#;
    let path = write_temp_toml("memory-refalsify-off.toml", opted_out);
    let config = load_config(&path).unwrap();
    assert!(config.memory.enabled);
    assert!(!config.memory.refalsify);
    // The opt-out is orthogonal to retention — `max_episodes` still defaults.
    assert_eq!(config.memory.max_episodes, 256);
}

// ---------------------------------------------------------------------------
// envelope-v5 (turn-6 spec §3.1)
// ---------------------------------------------------------------------------

/// `envelope = "v5"` with `think_preseed = true` is consistent (v5 implies
/// the pre-seed), never a conflict error.
#[test]
fn envelope_v5_with_think_preseed_true_parses() {
    let toml = r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = false, python = "python3" }

[models.m]
path = "/models/m.gguf"
envelope = "v5"
think_preseed = true
"#;
    let path = write_temp_toml("envelope-v5-preseed-true.toml", toml);
    let config = load_config(&path).unwrap();
    let lens = config.models.get("m").unwrap().envelope_lens().unwrap();
    assert_eq!(lens, EnvelopeLens::V5);
}

/// `"v5"` parses; `done_declares()` is true for V5 ONLY; the three carried
/// predicates hold (v5 = v4 + the declared done); the lens name is pinned.
#[test]
fn envelope_v5_parses_and_declares_done() {
    let toml = r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = false, python = "python3" }

[models.m]
path = "/models/m.gguf"
envelope = "v5"
"#;
    let path = write_temp_toml("envelope-v5.toml", toml);
    let config = load_config(&path).unwrap();
    let lens = config.models.get("m").unwrap().envelope_lens().unwrap();
    assert_eq!(lens, EnvelopeLens::V5);
    assert_eq!(lens.lens_name(), "bloomery-task-envelope-v5");
    assert!(lens.think_preseed() && lens.action_stop() && lens.grant_line());
    assert!(lens.done_declares());
    for other in [
        EnvelopeLens::V1,
        EnvelopeLens::V2,
        EnvelopeLens::V3,
        EnvelopeLens::V4,
    ] {
        assert!(!other.done_declares(), "{other:?}");
    }
}

#[test]
fn basalt_section_and_model_fields_parse() {
    let toml = r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = false, python = "python3" }

[basalt]
bin = "/opt/basalt/bin/basalt"
host = "127.0.0.1"
port = 8082
kv = "int8"
max_context = 65536
conversation_cache_mib = 0
ple_io = "direct"
max_running = 1
extra_args = ["--fit-max-tokens", "4096"]

[models.qwen4]
path = "/models/Qwen4-35B-A3B-abliterated-NVFP4.basalt"
kv = "int8"
max_context = 32768
conversation_cache_mib = 0
weights_vram_mib = 12288
"#;
    let path = write_temp_toml("basalt-native.toml", toml);
    let config = load_config(&path).unwrap();
    assert_eq!(
        config.basalt.bin,
        std::path::PathBuf::from("/opt/basalt/bin/basalt")
    );
    assert_eq!(config.basalt.host, "127.0.0.1");
    assert_eq!(config.basalt.port, 8082);
    assert_eq!(config.basalt.conversation_cache_mib, 0);
    assert_eq!(config.basalt.ple_io.as_deref(), Some("direct"));
    assert_eq!(config.basalt.max_running, Some(1));
    assert_eq!(
        config.basalt.extra_args,
        vec!["--fit-max-tokens".to_string(), "4096".to_string()]
    );
    let spec = config.models.get("qwen4").unwrap();
    assert_eq!(
        spec.path(),
        std::path::Path::new("/models/Qwen4-35B-A3B-abliterated-NVFP4.basalt")
    );
    assert_eq!(spec.kv(), Some("int8"));
    assert_eq!(spec.max_context(), Some(32768));
    assert_eq!(spec.conversation_cache_mib(), Some(0));
}

#[test]
fn gpu_swap_inherits_passthrough_lock_and_can_override() {
    let inherited = r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = false, python = "python3" }

[models]
llama = "/models/llama.gguf"

[passthrough]
lock_path = "/tmp/custom-swap.lock"
hold_secs = 12
"#;
    let path = write_temp_toml("gpu-swap-inherit.toml", inherited);
    let config = load_config(&path).unwrap();
    let gate = config.swap_gate(None);
    assert_eq!(
        gate.lock_path,
        std::path::PathBuf::from("/tmp/custom-swap.lock")
    );
    assert_eq!(gate.hold_secs, 12);

    let overridden = r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = false, python = "python3" }

[models]
llama = "/models/llama.gguf"

[passthrough]
lock_path = "/tmp/custom-swap.lock"
hold_secs = 12

[gpu_swap]
lock_path = "/tmp/shared-swap.lock"
hold_secs = 30
"#;
    let path = write_temp_toml("gpu-swap-override.toml", overridden);
    let config = load_config(&path).unwrap();
    let gate = config.swap_gate(None);
    assert_eq!(
        gate.lock_path,
        std::path::PathBuf::from("/tmp/shared-swap.lock")
    );
    assert_eq!(gate.hold_secs, 30);
    assert_eq!(
        config.passthrough.lock_path,
        std::path::PathBuf::from("/tmp/custom-swap.lock")
    );
}

#[test]
fn omitted_basalt_section_defaults_cache_off() {
    let toml = r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = false, python = "python3" }

[models]
llama = "/models/llama.gguf"
"#;
    let path = write_temp_toml("basalt-defaults.toml", toml);
    let config = load_config(&path).unwrap();
    assert_eq!(config.basalt.conversation_cache_mib, 0);
    assert_eq!(config.basalt.kv, "int8");
    assert_eq!(config.basalt.port, 8082);
    assert_eq!(config.basalt.host, "127.0.0.1");
    assert_eq!(config.basalt.ple_io, None);
    assert_eq!(config.basalt.max_running, None);
    assert!(config.basalt.extra_args.is_empty());
}

fn kv_cache_toml(model_lines: &str) -> String {
    format!(
        r#"
port = 9000
data_dir = "/tmp/bloomery-daemon-test-data"
tier = {{ name = "enthusiast-16gb", emulated = false }}
assay = {{ enabled = false, python = "python3" }}

[models."qwen"]
path = "/mnt/extra/models/qwen.gguf"
{model_lines}
"#
    )
}

/// Quantized KV is opt-in per model: absent keys are f16 with q8_0 not
/// allowed, today's behavior.
#[test]
fn kv_cache_defaults_to_f16_and_q8_0_off() {
    let path = write_temp_toml("kv-cache-default.toml", &kv_cache_toml(""));
    let config = load_config(&path).unwrap();
    let model = config.models.get("qwen").unwrap();
    assert_eq!(
        model.kv_cache_type().unwrap(),
        bloomery_substrate::KvCacheType::F16
    );
    assert!(!model.allow_q8_0_kv());
    assert!(!model.defuse_user_defined_tokens(), "off unless configured");
}

#[test]
fn defuse_user_defined_tokens_parses_per_model() {
    let path = write_temp_toml(
        "defuse-user-defined.toml",
        &kv_cache_toml("defuse_user_defined_tokens = true"),
    );
    let config = load_config(&path).unwrap();
    assert!(config
        .models
        .get("qwen")
        .unwrap()
        .defuse_user_defined_tokens());
}

#[test]
fn kv_cache_q8_0_and_the_allow_flag_parse() {
    let path = write_temp_toml(
        "kv-cache-q8.toml",
        &kv_cache_toml("kv_cache = \"q8_0\"\nallow_q8_0_kv = true"),
    );
    let config = load_config(&path).unwrap();
    let model = config.models.get("qwen").unwrap();
    assert_eq!(
        model.kv_cache_type().unwrap(),
        bloomery_substrate::KvCacheType::Q8_0
    );
    assert!(model.allow_q8_0_kv());
}

/// An unknown spelling is a named config error at load, never a silent f16.
#[test]
fn an_unknown_kv_cache_is_a_named_config_error() {
    let path = write_temp_toml("kv-cache-bad.toml", &kv_cache_toml("kv_cache = \"q4_0\""));
    let err = load_config(&path).unwrap_err();
    assert!(err.contains("model qwen") && err.contains("q4_0"), "{err}");
}

/// Timed priority is off unless configured.
#[test]
fn priority_hold_is_off_by_default_and_parses_when_set() {
    let base = kv_cache_toml("");
    let path = write_temp_toml("priority-hold-off.toml", &base);
    let config = load_config(&path).unwrap();
    assert_eq!(config.priority_hold_secs, None);
    assert_eq!(config.priority_after_hold, 0);

    let on = format!("priority_hold_secs = 300\npriority_after_hold = 20\n{base}");
    let path = write_temp_toml("priority-hold-on.toml", &on);
    let config = load_config(&path).unwrap();
    assert_eq!(config.priority_hold_secs, Some(300));
    assert_eq!(config.priority_after_hold, 20);
}

/// A folder that is not absolute would be looked up from wherever the task
/// works, and a colon would make two of one.
#[test]
fn run_path_takes_absolute_folders_only() {
    let toml = |dir: &str| {
        format!(
            "data_dir = \"/tmp/x\"\nrun_path = [\"{dir}\"]\n\
             tier = {{ name = \"t\", emulated = false }}\nassay = {{ enabled = false }}\n\n\
             [models]\nm = \"/m.gguf\"\n"
        )
    };
    let good = write_temp_toml("run-path-good.toml", &toml("/opt/venv/bin"));
    let config = load_config(&good).unwrap();
    assert_eq!(config.run_path, [std::path::PathBuf::from("/opt/venv/bin")]);
    for bad in ["venv/bin", "~/venv/bin", "/a:/b"] {
        let path = write_temp_toml("run-path-bad.toml", &toml(bad));
        let err = load_config(&path).unwrap_err();
        assert!(err.contains("run_path") && err.contains(bad), "{err}");
    }
}

/// A config from before the section, and one that sets half of it.
#[test]
fn queue_limits_have_defaults() {
    let toml = |queue: &str| {
        format!(
            "data_dir = \"/tmp/x\"\ntier = {{ name = \"t\", emulated = false }}\n\
             assay = {{ enabled = false }}\n\n[models]\nm = \"/m.gguf\"\n{queue}"
        )
    };
    for (section, max_waiting, max_wait_secs) in
        [("", 64, 900), ("\n[queue]\nmax_waiting = 0\n", 0, 900)]
    {
        let path = write_temp_toml("queue.toml", &toml(section));
        let queue = load_config(&path).unwrap().queue;
        assert_eq!(
            (queue.max_waiting, queue.max_wait_secs),
            (max_waiting, max_wait_secs)
        );
    }
}
