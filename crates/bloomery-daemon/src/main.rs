// bloomery — an operating layer for local LLMs.
// Copyright (C) 2026 Brice Lancaster
//
// This program is free software: you can redistribute it and/or modify it
// under the terms of the GNU Affero General Public License, version 3, as
// published by the Free Software Foundation.
//
// This program is distributed in the hope that it will be useful, but WITHOUT
// ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
// FITNESS FOR A PARTICULAR PURPOSE. See the GNU Affero General Public License
// for more details.
//
// You should have received a copy of the GNU Affero General Public License
// along with this program. If not, see <https://www.gnu.org/licenses/>.
//
// Commercial licensing is available as an alternative to the AGPL — see
// LICENSING.md.

//! Daemon entry point.
//!
//! Boots (parse `--config`, load it, open the boot journal, record
//! `Event::Boot`), then hands off to what serves the configured models: the
//! llama.cpp substrate for GGUF files (the `llama` feature), or the native
//! Basalt substrate for a `.basalt` pack (the `basalt` feature). Both are off
//! by default so the rest of the workspace — build and test suite alike —
//! stays GPU-free and toolchain-free (see `bloomery-substrate/Cargo.toml`).
//! A build that has neither can still forward `/v1` to an engine of its own
//! when `[passthrough]` is enabled and `[models]` is empty. Otherwise it
//! refuses to start with a named reason rather than silently serving a
//! `Pager` that can never load a model.

use std::path::PathBuf;

use bloomery_core::journal::{Event, Journal};
use bloomery_daemon::config::{load_config, Config};

fn parse_config_path(args: &[String]) -> Result<PathBuf, String> {
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == "--config" {
            return iter
                .next()
                .map(PathBuf::from)
                .ok_or_else(|| "--config requires a path argument".to_string());
        }
    }
    Err("missing required --config <path> argument".to_string())
}

fn fail(msg: impl std::fmt::Display) -> ! {
    eprintln!("bloomery-daemon: {msg}");
    std::process::exit(1);
}

fn resolved_passthrough(config: &Config) -> bloomery_daemon::passthrough::PassthroughConfig {
    let mut passthrough = config.passthrough.clone();
    let gate = config.swap_gate(None);
    passthrough.lock_path = gate.lock_path;
    passthrough.hold_secs = gate.hold_secs;
    passthrough.journal = Some(config.data_dir.join("journal").join("forwarded.jsonl"));
    passthrough
}

#[cfg(feature = "basalt")]
fn native_basalt_origin(config: &Config) -> String {
    if let Some(url) = &config.basalt.base_url {
        url.trim_end_matches('/')
            .trim_end_matches("/v1")
            .to_string()
    } else {
        format!("http://{}:{}", config.basalt.host, config.basalt.port)
    }
}

/// Brings back the agents of the last start. The models have to be known by
/// now, and nobody may have been served yet.
#[cfg(any(feature = "llama", feature = "basalt"))]
fn keep_agents<S: bloomery_substrate::Substrate>(
    pager: &mut bloomery_daemon::pager::Pager<S>,
    config: &Config,
) {
    let dir = config.data_dir.join("agents");
    let back = pager
        .keep_agents(&dir, config.agent_keep_days)
        .unwrap_or_else(|e| {
            fail(format!(
                "failed to read the agents in {}: {e}",
                dir.display()
            ))
        });
    if back > 0 {
        println!("bloomery-daemon: {back} agent(s) of an earlier start are back");
    }
}

/// Has finished chats wait in the folder that the config names. One that is
/// missing now may turn up later, so it is no reason not to start.
#[cfg(feature = "llama")]
fn keep_chats_on_disk<S: bloomery_substrate::Substrate>(
    pager: &mut bloomery_daemon::pager::Pager<S>,
    config: &Config,
) {
    let Some(dir) = &config.kept_chats_dir else {
        return;
    };
    if !dir.is_absolute() {
        fail(format!(
            "kept_chats_dir has to be a whole path, not {}",
            dir.display()
        ));
    }
    let limit = config.kept_chats_disk_mib.saturating_mul(1024 * 1024);
    let reserve = bloomery_daemon::pager::CHAT_DISK_RESERVE;
    match pager.set_chat_disk(dir, limit, reserve) {
        Ok(None) => println!("bloomery-daemon: finished chats wait in {}", dir.display()),
        Ok(Some(why)) => eprintln!("bloomery-daemon: {why}"),
        Err(e) => fail(format!("failed to write the journal: {e}")),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let config_path = parse_config_path(&args).unwrap_or_else(|e| fail(e));

    let config = load_config(&config_path).unwrap_or_else(|e| fail(format!("config: {e}")));

    let journal_dir = config.data_dir.join("journal");
    bloomery_daemon::private::folder(&journal_dir)
        .unwrap_or_else(|e| fail(format!("failed to create journal dir: {e}")));

    let boot_ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let journal_path = journal_dir.join(format!("boot-{boot_ts}.jsonl"));

    let mut journal = Journal::open(&journal_path)
        .unwrap_or_else(|e| fail(format!("failed to open journal: {e}")));

    journal
        .append(&Event::Boot {
            version: env!("CARGO_PKG_VERSION").to_string(),
        })
        .unwrap_or_else(|e| fail(format!("failed to append boot event: {e}")));

    run(config, journal);
}

fn run(config: Config, journal: Journal) -> ! {
    let basalt_models = config
        .models
        .values()
        .filter(|spec| bloomery_core::gguf::is_basalt_pack(spec.path()))
        .count();
    let other_models = config.models.len().saturating_sub(basalt_models);
    if basalt_models > 0 && other_models > 0 {
        fail("mixed GGUF and .basalt models in one boot are not supported");
    }
    if basalt_models > 0 {
        #[cfg(feature = "basalt")]
        {
            run_basalt(config, journal);
        }
        #[cfg(not(feature = "basalt"))]
        {
            fail(
                "configured models include a .basalt pack; rebuild with `--features basalt` \
                 to load it as a native substrate",
            );
        }
    }
    #[cfg(feature = "llama")]
    {
        run_llama(config, journal);
    }
    #[cfg(not(feature = "llama"))]
    {
        run_passthrough(config, journal);
    }
}

/// Builds a real `Pager<LlamaSubstrate>` from the operator's config, serves it,
/// and runs POST against it.
///
/// **Boot order matters and is not arbitrary** (the chicken-and-egg the
/// spec's §4.7 resolves — see `bloomery_daemon::post` for the argument):
///
/// 1. Wire policy the pager has no opinion about — overhead, request
///    defaults, `allow_unprofiled`, the declared tier.
/// 2. Register every configured model **unprofiled**. A profile can only be
///    produced by probing a *serving* daemon, so at this point none exists.
/// 3. Open the provisional-admission window (`posting`) *before* the socket
///    binds, so nothing can arrive between bind and flag.
/// 4. Serve.
/// 5. Run POST on its own thread — assay talks to this daemon's own `/v1`
///    surface, so the accept loop must be answering while it works — which
///    attaches what it measures and closes the window when it finishes.
/// 6. On that same thread, strictly after POST returns `Ok`, run the G4
///    codec probe (`codec_probe::run_boot_codec_probe`) when
///    `tasks_enabled` says there is a mutating-verb surface worth gating —
///    see that module's docs for the full boot decision table.
#[cfg(feature = "llama")]
fn run_llama(config: Config, journal: Journal) -> ! {
    use std::process::Command;
    use std::sync::{Arc, Mutex};

    use bloomery_core::gguf::parse_model_meta;
    use bloomery_core::vram::{free_vram_bytes, process_vram_bytes, used_vram_bytes};
    use bloomery_daemon::agents::ImageStore;
    use bloomery_daemon::codec_probe::{
        run_boot_codec_probe, run_boot_g5_probe, should_run_codec_probe,
        G5_POST_DISABLED_SKIP_REASON, POST_DISABLED_CODEC_SKIP_REASON,
    };
    use bloomery_daemon::drift::ProfileStore;
    use bloomery_daemon::http::serve_daemon_with_gate;
    use bloomery_daemon::memory::build_memory;
    use bloomery_daemon::pager::Pager;
    use bloomery_daemon::post::{run_post, PostRunner};
    use bloomery_daemon::swap::SwapContext;
    use bloomery_substrate::llama::LlamaSubstrate;

    let substrate = LlamaSubstrate::new()
        .unwrap_or_else(|e| fail(format!("failed to initialize the llama backend: {e:?}")));

    let images_dir = config.data_dir.join("images");
    let images = ImageStore::open(&images_dir)
        .unwrap_or_else(|e| fail(format!("failed to open image store: {e}")));

    // One-shot boot-time read: the `free_vram` closure `Pager::new` takes is
    // a STATIC budget, measured once and closed over, never a live
    // per-placement probe (Task 13's pinned convention — a live read would
    // already exclude this pager's own residents and double-count them).
    let probe = free_vram_bytes(|cmd, args| {
        let output = Command::new(cmd).args(args).output()?;
        Ok(String::from_utf8_lossy(&output.stdout).into_owned())
    });
    if probe.is_none() {
        eprintln!(
            "bloomery-daemon: warning: could not measure free VRAM (nvidia-smi missing or its \
             output was unparseable); residency will be capped at one resident agent"
        );
    }

    let mut pager = Pager::new(substrate, journal, images, Box::new(move || probe));
    // One-shot boot used-sample: the baseline for post-boot growth.
    // Occupancy already present at boot has already lowered `probe`, so
    // admission compares growth against that remaining free budget.
    let smi = |cmd: &str, args: &[&str]| {
        let output = Command::new(cmd).args(args).output()?;
        Ok(String::from_utf8_lossy(&output.stdout).into_owned())
    };
    let pid = std::process::id();
    let boot_total = used_vram_bytes(smi);
    let boot_own = process_vram_bytes(smi, pid);
    let boot_external = match (boot_total, boot_own) {
        (Some(total), Some(own)) if total >= own => Some(total - own),
        _ => None,
    };
    pager.set_boot_used_bytes(boot_external);
    // Live used-sample, admission only: computes the external residual
    // (driver used minus bloomery's own process memory). It does not
    // replace the boot-time free budget closed over above, and it is
    // never subtracted from that budget.
    pager.set_used_vram(Box::new(move || used_vram_bytes(smi)));
    pager.set_own_vram(Box::new(move || process_vram_bytes(smi, pid)));
    // Binding obligation carried from Task 13: `Pager`'s own default
    // overhead is zero, and this is the daemon's real construction path, so
    // it must wire the operator's configured overhead itself. The same
    // applies to every other policy default below — the pager ships
    // permissive/zero values precisely so this one site is the only place
    // an operator's config takes effect.
    pager.set_overhead_bytes(config.overhead_mib.saturating_mul(1024 * 1024));
    pager.set_ctx_overhead_bytes(config.ctx_overhead_mib.saturating_mul(1024 * 1024));
    pager.set_image_ram_bytes(config.image_ram_mib.saturating_mul(1024 * 1024));
    pager.set_kept_chats(config.kept_chats);
    keep_chats_on_disk(&mut pager, &config);
    pager.set_unload_idle_models(config.unload_idle_models);
    pager.set_boot_tag(std::time::SystemTime::now());
    pager.set_digest_cache(&config.data_dir.join("model-digests.json"));
    pager.set_defaults(config.default_priority, config.default_budget_tokens);
    pager.set_queue(config.queue);
    pager.set_allow_unprofiled(config.allow_unprofiled);
    pager.set_tier(&config.tier.name, config.tier.emulated);
    pager.set_time_share_quantum_ms(config.time_share_quantum_secs.saturating_mul(1000));
    pager.set_priority_hold(
        config
            .priority_hold_secs
            .map(|secs| secs.saturating_mul(1000)),
        config.priority_after_hold,
    );
    pager.set_tasks_enabled(config.tasks_enabled);
    pager.set_exec_bounds(bloomery_daemon::task::ExecBounds {
        read_cap_bytes: config.read_cap_bytes,
        find_result_cap: config.find_result_cap,
        run_output_cap_bytes: config.run_output_cap_bytes,
        run_timeout_secs: config.run_timeout_secs,
        run_path: config.run_path.clone(),
    });
    // A single shared file every task run appends to, distinct from the
    // boot journal above (`journal_path`) — see `task::registry`'s module
    // docs for why a fresh `Journal` handle per task run is safe against
    // this one file specifically.
    pager.set_task_journal_path(config.data_dir.join("journal").join("tasks.jsonl"));
    // The drift watch's filing cabinet (drift-watch design §5). Wired onto the
    // pager because the operator bless route (`POST /models/{name}/bless`) runs
    // on a request thread whose only handle on this daemon is the shared pager;
    // the boot POST below is handed the very same path, so the two cannot come
    // to disagree about where a model's profiles live. Set unconditionally —
    // with `assay.enabled = false` nothing ever writes a current profile there,
    // and the bless route answers that state by name rather than by pointing at
    // a directory this daemon was never told about.
    let profiles_dir = config.data_dir.join("profiles");
    pager.set_profiles_dir(profiles_dir.clone());

    // Unprofiled on purpose: POST is the only source of a profile, and it
    // cannot run until this daemon is serving.
    for (name, spec) in &config.models {
        let path = spec.path();
        let meta = parse_model_meta(path).unwrap_or_else(|e| {
            fail(format!(
                "model {name}: could not read {}: {e}",
                path.display()
            ))
        });
        pager
            .register_model(name, path, meta, None)
            .unwrap_or_else(|e| fail(format!("model {name}: {e}")));
        // Task 3, spec §2/§3/§4: per-model tuning from the config's `Tuned`
        // shape. MiB->bytes conversion happens HERE — the pager speaks
        // bytes only, same as `overhead_mib`/`ctx_overhead_mib` just above.
        // `None` for either field is "no override": today's full-charge,
        // full-offload behavior.
        let weights_vram_bytes = spec
            .weights_vram_mib()
            .map(|mib| mib.saturating_mul(1024 * 1024));
        pager
            .set_model_tuning(name, spec.n_gpu_layers(), weights_vram_bytes)
            .unwrap_or_else(|e| fail(format!("model {name}: {e}")));
        // Amendments 2/3 (docs/superpowers/evidence/2026-08-15-g4-protocol.md
        // §10/§11): an explicit per-model operator choice, wired the same
        // way as every other tuning field above — `main.rs` is the one
        // place a config value takes effect. `load_config` already
        // validated every model's envelope (config.rs), so this `Result` is
        // never actually `Err` here — handled the same uniform way as this
        // loop's other accessors rather than an `.expect` that would read as
        // a special case.
        let envelope = spec
            .envelope_lens()
            .unwrap_or_else(|e| fail(format!("model {name}: {e}")));
        pager
            .set_model_envelope(name, envelope)
            .unwrap_or_else(|e| fail(format!("model {name}: {e}")));
        // Spec §10 addendum (declared KV-per-token override): same wiring
        // shape as `weights_vram_mib` just above, but no MiB->bytes
        // conversion — `kv_per_token_bytes` is already declared in bytes
        // (spec §10: "Per-model config `kv_per_token_bytes = N` (bytes)").
        pager
            .set_kv_per_token_bytes(name, spec.kv_per_token_bytes())
            .unwrap_or_else(|e| fail(format!("model {name}: {e}")));
        // Quantized KV (`kv_cache` / `allow_q8_0_kv`): validated by
        // `load_config`, so the `Err` arm is the same uniform handling as
        // the envelope above, not a reachable path.
        let kv_cache = spec
            .kv_cache_type()
            .unwrap_or_else(|e| fail(format!("model {name}: {e}")));
        pager
            .set_model_kv_cache(name, kv_cache, spec.allow_q8_0_kv())
            .unwrap_or_else(|e| fail(format!("model {name}: {e}")));
        pager
            .set_model_defuse_user_defined(name, spec.defuse_user_defined_tokens())
            .unwrap_or_else(|e| fail(format!("model {name}: {e}")));
        pager
            .set_model_pinned(name, spec.pinned())
            .unwrap_or_else(|e| fail(format!("model {name}: {e}")));
    }

    keep_agents(&mut pager, &config);

    // Opened before the socket binds, so no request can arrive in the gap
    // between "serving" and "provisionally admitting". `run_post` closes it.
    if config.assay.enabled {
        pager.set_posting(true);
    }

    let pager = Arc::new(Mutex::new(pager));
    // The swap-candidate seam's collaborators (design §4), wired
    // unconditionally for the same reason `set_profiles_dir` above is: the
    // route runs on a request thread, and with `assay.enabled = false` nothing
    // ever blesses a baseline, so the endpoint answers `no_baseline` by name
    // rather than pointing at machinery this daemon was never told about. The
    // interpreter and the probe cap are POST's own, so a candidate is measured
    // by exactly the instrument every configured model was.
    let swap = Arc::new(SwapContext::new(
        config.assay.python.clone(),
        std::time::Duration::from_secs(config.assay.probe_timeout_secs),
        ProfileStore::new(profiles_dir.clone()),
        config.tier.clone(),
    ));
    // Task 8, memory-organ design §6/§7: built once, at boot, from the
    // operator's `[memory]` config — a load failure degrades to
    // `disabled_reason` rather than blocking boot, so this call never fails.
    let memory = build_memory(&config.memory, &config.data_dir);
    let (bound_port, handle) = serve_daemon_with_gate(
        Arc::clone(&pager),
        config.port,
        swap,
        memory,
        resolved_passthrough(&config),
        // llama.cpp shares this process: there is no engine to wait for
        // once the swap has given the GPU back.
        Some(config.swap_gate(None)),
        config.http.clone(),
    );
    println!(
        "bloomery-daemon serving on 127.0.0.1:{bound_port} (data_dir={}; models: {}; tier: {} \
         {}; POST: {})",
        config.data_dir.display(),
        config.models.len(),
        config.tier.name,
        if config.tier.emulated {
            "emulated"
        } else {
            "real-hardware"
        },
        if config.assay.enabled {
            "running"
        } else {
            "disabled"
        },
    );

    if config.assay.enabled {
        std::fs::create_dir_all(&profiles_dir)
            .unwrap_or_else(|e| fail(format!("failed to create profiles dir: {e}")));
        let models: Vec<String> = config.models.keys().cloned().collect();
        // G5 (docs/superpowers/evidence/2026-08-16-g5-protocol.md §1):
        // per-model opt-in, computed the same way `models` above is — every
        // configured name whose spec has `g5_probe = true`.
        // Each opted-in model travels with its envelope lens (turn-6 spec
        // §5.1): the G5 probe selects the instrument per envelope. An
        // unparseable envelope value is a config error and fails the boot
        // here, exactly as the pager's own registration path would.
        let g5_models: Vec<(String, bloomery_daemon::config::EnvelopeLens)> = config
            .models
            .iter()
            .filter(|(_, spec)| spec.g5_probe())
            .map(|(name, spec)| {
                let lens = spec
                    .envelope_lens()
                    .unwrap_or_else(|e| fail(format!("model {name:?}: {e}")));
                (name.clone(), lens)
            })
            .collect();
        let tier = config.tier.clone();
        let python = config.assay.python.clone();
        let post_pager = Arc::clone(&pager);
        let tasks_enabled = config.tasks_enabled;
        let codec_scratch_dir = config.data_dir.join("codec-probe");
        let probe_timeout = std::time::Duration::from_secs(config.assay.probe_timeout_secs);
        std::thread::spawn(move || {
            let runner = PostRunner::new(python, probe_timeout);
            match run_post(
                &post_pager,
                &runner,
                &models,
                bound_port,
                &tier,
                &profiles_dir,
            ) {
                Ok(()) => {
                    // Strictly after `run_post`: every model's profile is
                    // attached and `posting` has cleared, so the probe
                    // measures under exactly the codec every other request
                    // would dispatch under (protocol §4). `assay.enabled` is
                    // `true` here by construction (this is that branch).
                    if should_run_codec_probe(true, tasks_enabled) {
                        if let Err(e) =
                            run_boot_codec_probe(&post_pager, &models, &codec_scratch_dir)
                        {
                            // Same reasoning as `run_post`'s own `Err` arm
                            // below: each model's outcome is journaled by
                            // `run_boot_codec_probe` itself, so reaching
                            // here means the *journal* failed.
                            eprintln!(
                                "bloomery-daemon: codec probe could not record its result: {e}"
                            );
                        } else if let Err(e) =
                            run_boot_g5_probe(&post_pager, &g5_models, &codec_scratch_dir)
                        {
                            // G5 (protocol §1): strictly after G4 completes,
                            // same "the journal itself is the only failure
                            // that reaches here" reasoning as the G4 arm
                            // above — every per-model outcome is journaled
                            // by `run_boot_g5_probe` itself.
                            eprintln!(
                                "bloomery-daemon: G5 refusal probe could not record its result: {e}"
                            );
                        }
                    }
                }
                Err(e) => {
                    // The individual probe outcomes are journaled by
                    // `run_post` itself; reaching here means the *journal*
                    // failed, which is the one thing that cannot be
                    // journaled. The codec probe is skipped too: POST's own
                    // journal write is broken, so there is nowhere honest
                    // left to record the codec probe's outcome either.
                    eprintln!("bloomery-daemon: POST could not record its result: {e}");
                }
            }
        });
    } else {
        // Not silence: a daemon booting with POST off is a daemon whose
        // models will never be profiled, and law 5 refuses every one of them
        // unless the operator also set `allow_unprofiled`.
        let mut p = pager
            .lock()
            .unwrap_or_else(|_| fail("pager poisoned before boot completed"));
        p.journal_degraded("POST disabled by config".to_string())
            .unwrap_or_else(|e| fail(format!("failed to journal degraded boot: {e}")));
        if config.tasks_enabled {
            // The codec probe measures the codec POST would have attached a
            // profile for, and there is no serving window for it to run
            // against either, so every model stays unmeasured for the
            // mutating-verb gate too — one more line beside the one above,
            // because the operator turned the task surface on and deserves
            // to know why it stays refused. `!tasks_enabled` gets no line at
            // all: the surface is dark, and `/status` already tells the
            // truth (`mutating_verbs: false`, `codec_gate: null`).
            p.journal_degraded(POST_DISABLED_CODEC_SKIP_REASON.to_string())
                .unwrap_or_else(|e| fail(format!("failed to journal codec-probe skip: {e}")));
            // G5's own mirrored skip line, gated on "at least one model
            // opted in" — see `G5_POST_DISABLED_SKIP_REASON`'s doc comment.
            if config.models.values().any(|spec| spec.g5_probe()) {
                p.journal_degraded(G5_POST_DISABLED_SKIP_REASON.to_string())
                    .unwrap_or_else(|e| fail(format!("failed to journal G5-probe skip: {e}")));
            }
        }
    }
    bloomery_daemon::stop::run_until_stopped(handle, &pager)
}

/// Without the `llama` feature, and with no `.basalt` pack to serve, there is
/// no substrate here. The daemon forwards `/v1` where `[passthrough]` is
/// enabled and otherwise refuses to start, rather than silently running a
/// `Pager` that can never load a model — a named, loud failure instead of a
/// daemon that looks alive and answers every request with `unknown_model`.
#[cfg(not(feature = "llama"))]
fn run_passthrough(config: Config, journal: Journal) -> ! {
    if !config.passthrough.enabled {
        fail(
            "built without the `llama` or `basalt` feature; this daemon build cannot load models \
             and serves no requests (rebuild with `--features llama` or `--features basalt`, \
             or enable [passthrough] for a Basalt proxy)",
        )
    }
    use std::sync::{Arc, Mutex};

    use bloomery_daemon::agents::ImageStore;
    use bloomery_daemon::drift::ProfileStore;
    use bloomery_daemon::http::serve_daemon_with_gate;
    use bloomery_daemon::memory::build_memory;
    use bloomery_daemon::pager::Pager;
    use bloomery_daemon::swap::SwapContext;
    use bloomery_substrate::fake::FakeSubstrate;

    if !config.models.is_empty() {
        fail("passthrough-only boot cannot register local models without the `llama` or `basalt` feature")
    }

    let images_dir = config.data_dir.join("images");
    let images = ImageStore::new(&images_dir)
        .unwrap_or_else(|e| fail(format!("failed to open image store: {e}")));
    let pager = Pager::new(FakeSubstrate::new(), journal, images, Box::new(|| None));
    let pager = Arc::new(Mutex::new(pager));
    let profiles_dir = config.data_dir.join("profiles");
    let swap = Arc::new(SwapContext::new(
        config.assay.python.clone(),
        std::time::Duration::from_secs(config.assay.probe_timeout_secs),
        ProfileStore::new(profiles_dir),
        config.tier.clone(),
    ));
    let memory = build_memory(&config.memory, &config.data_dir);
    let (bound_port, handle) = serve_daemon_with_gate(
        Arc::clone(&pager),
        config.port,
        swap,
        memory,
        resolved_passthrough(&config),
        None,
        config.http.clone(),
    );
    println!(
        "bloomery-daemon serving on 127.0.0.1:{bound_port} (passthrough to {}; model: {})",
        config.passthrough.base_url, config.passthrough.model
    );
    bloomery_daemon::stop::run_until_stopped(handle, &pager)
}

/// Native `.basalt` boot: start or attach to Basalt, read measured geometry,
/// register the pack, then serve and run POST against bloomery's own `/v1`.
#[cfg(feature = "basalt")]
fn run_basalt(config: Config, journal: Journal) -> ! {
    use std::process::Command;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use bloomery_core::gguf::parse_model_meta;
    use bloomery_core::vram::{free_vram_bytes, process_vram_bytes, used_vram_bytes};
    use bloomery_daemon::agents::ImageStore;
    use bloomery_daemon::codec_probe::{
        run_boot_codec_probe, run_boot_g5_probe, should_run_codec_probe,
        G5_POST_DISABLED_SKIP_REASON, POST_DISABLED_CODEC_SKIP_REASON,
    };
    use bloomery_daemon::drift::ProfileStore;
    use bloomery_daemon::http::serve_daemon_with_gate;
    use bloomery_daemon::memory::build_memory;
    use bloomery_daemon::pager::Pager;
    use bloomery_daemon::post::{run_post, PostRunner};
    use bloomery_daemon::swap::SwapContext;
    use bloomery_substrate::basalt::{BasaltConfig, BasaltSubstrate};
    use bloomery_substrate::Substrate;

    if config.models.len() != 1 {
        fail("native Basalt boot currently serves exactly one .basalt model");
    }
    let (name, spec) = config.models.iter().next().expect("one model");
    let path = spec.path();

    if config.basalt.reply_timeout_secs == 0 {
        fail("config: [basalt] reply_timeout_secs must be at least 1");
    }
    let substrate_cfg = BasaltConfig {
        base_url: config.basalt.base_url.clone(),
        bin: spec
            .basalt_bin()
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| config.basalt.bin.clone()),
        host: config.basalt.host.clone(),
        port: config.basalt.port,
        kv: spec
            .kv()
            .map(str::to_string)
            .unwrap_or_else(|| config.basalt.kv.clone()),
        max_context: spec.max_context().unwrap_or(config.basalt.max_context),
        conversation_cache_mib: spec
            .conversation_cache_mib()
            .unwrap_or(config.basalt.conversation_cache_mib),
        ready_wait: Duration::from_secs(180),
        reply_wait: Duration::from_secs(config.basalt.reply_timeout_secs),
        model: name.clone(),
        ple_io: config.basalt.ple_io.clone(),
        max_running: config.basalt.max_running,
        extra_args: config.basalt.extra_args.clone(),
    };
    if substrate_cfg.conversation_cache_mib != 0 {
        eprintln!(
            "bloomery-daemon: warning: conversation_cache_mib is {}; native paging expects 0 so \
             bloomery owns suspend and resume",
            substrate_cfg.conversation_cache_mib
        );
    }

    let mut substrate = BasaltSubstrate::new(substrate_cfg.clone());
    let geometry = substrate
        .prepare(path, name)
        .unwrap_or_else(|e| fail(format!("model {name}: {e:?}")));
    // Keep the process the prepare step started: load_model on first place
    // is idempotent for the same pack path.
    let _ = substrate
        .load_model(path, u32::MAX)
        .unwrap_or_else(|e| fail(format!("model {name}: {e:?}")));

    let images_dir = config.data_dir.join("images");
    let images = ImageStore::open(&images_dir)
        .unwrap_or_else(|e| fail(format!("failed to open image store: {e}")));

    let smi = |cmd: &str, args: &[&str]| {
        let output = Command::new(cmd).args(args).output()?;
        Ok(String::from_utf8_lossy(&output.stdout).into_owned())
    };
    let weights_vram_bytes = bloomery_daemon::basalt_boot::basalt_weights_charge_bytes(
        spec.weights_vram_mib(),
        geometry.weights_vram_bytes,
    );
    let (child_pid, listen_port) = (substrate.child_pid(), substrate.listen_port());
    let basalt_pids = basalt_gpu_pids(child_pid, listen_port);
    let probed_free = free_vram_bytes(smi);
    let basalt_own = sum_process_vram_bytes(smi, &basalt_pids);
    let resident = bloomery_daemon::basalt_boot::basalt_resident_bytes(
        basalt_own,
        weights_vram_bytes.unwrap_or(0),
    );
    let probe = bloomery_daemon::basalt_boot::basalt_boot_vram_budget(probed_free, resident);
    if probe.is_none() {
        eprintln!(
            "bloomery-daemon: warning: could not measure free VRAM (nvidia-smi missing or its \
             output was unparseable); residency will be capped at one resident agent"
        );
    }

    let mut pager = Pager::new(substrate, journal, images, Box::new(move || probe));
    let pid = std::process::id();
    let boot_total = used_vram_bytes(smi);
    let boot_own = bloomery_daemon::basalt_boot::own_vram_with_basalt(
        process_vram_bytes(smi, pid),
        basalt_own.or(Some(0)),
    );
    let boot_external = match (boot_total, boot_own) {
        (Some(total), Some(own)) if total >= own => Some(total - own),
        _ => None,
    };
    pager.set_boot_used_bytes(boot_external);
    pager.set_used_vram(Box::new(move || used_vram_bytes(smi)));
    let identified_at_boot = basalt_own.is_some();
    pager.set_own_vram(Box::new(move || {
        bloomery_daemon::basalt_boot::own_vram_with_basalt(
            process_vram_bytes(smi, pid),
            bloomery_daemon::basalt_boot::live_basalt_bytes(
                identified_at_boot,
                || basalt_gpu_pids(child_pid, listen_port),
                |pids| sum_process_vram_bytes(smi, pids),
            ),
        )
    }));
    pager.set_overhead_bytes(config.overhead_mib.saturating_mul(1024 * 1024));
    pager.set_ctx_overhead_bytes(config.ctx_overhead_mib.saturating_mul(1024 * 1024));
    pager.set_image_ram_bytes(config.image_ram_mib.saturating_mul(1024 * 1024));
    pager.set_kept_chats(config.kept_chats);
    pager.set_boot_tag(std::time::SystemTime::now());
    pager.set_digest_cache(&config.data_dir.join("model-digests.json"));
    pager.set_defaults(config.default_priority, config.default_budget_tokens);
    pager.set_queue(config.queue);
    pager.set_allow_unprofiled(config.allow_unprofiled);
    pager.set_tier(&config.tier.name, config.tier.emulated);
    pager.set_time_share_quantum_ms(config.time_share_quantum_secs.saturating_mul(1000));
    pager.set_priority_hold(
        config
            .priority_hold_secs
            .map(|secs| secs.saturating_mul(1000)),
        config.priority_after_hold,
    );
    pager.set_tasks_enabled(config.tasks_enabled);
    pager.set_exec_bounds(bloomery_daemon::task::ExecBounds {
        read_cap_bytes: config.read_cap_bytes,
        find_result_cap: config.find_result_cap,
        run_output_cap_bytes: config.run_output_cap_bytes,
        run_timeout_secs: config.run_timeout_secs,
        run_path: config.run_path.clone(),
    });
    pager.set_task_journal_path(config.data_dir.join("journal").join("tasks.jsonl"));
    let profiles_dir = config.data_dir.join("profiles");
    pager.set_profiles_dir(profiles_dir.clone());

    let meta = parse_model_meta(path).unwrap_or_else(|e| {
        fail(format!(
            "model {name}: could not read {}: {e}",
            path.display()
        ))
    });
    pager
        .register_model(name, path, meta, None)
        .unwrap_or_else(|e| fail(format!("model {name}: {e}")));
    pager
        .apply_measured_geometry(name, geometry.kv_bytes_per_token, geometry.running_bytes)
        .unwrap_or_else(|e| fail(format!("model {name}: {e}")));
    if geometry.slots.is_none() || geometry.window.is_none() {
        eprintln!(
            "bloomery-daemon: warning: Basalt did not say how many sessions it keeps ({:?}) or \
             how large one can be ({:?}); a request past either limit fails inside Basalt",
            geometry.slots, geometry.window
        );
    }
    pager.set_engine_limits(geometry.slots, geometry.window);
    pager
        .set_model_tuning(name, spec.n_gpu_layers(), weights_vram_bytes)
        .unwrap_or_else(|e| fail(format!("model {name}: {e}")));
    let envelope = spec
        .envelope_lens()
        .unwrap_or_else(|e| fail(format!("model {name}: {e}")));
    pager
        .set_model_envelope(name, envelope)
        .unwrap_or_else(|e| fail(format!("model {name}: {e}")));
    pager
        .set_kv_per_token_bytes(name, spec.kv_per_token_bytes())
        .unwrap_or_else(|e| fail(format!("model {name}: {e}")));
    keep_agents(&mut pager, &config);

    if config.assay.enabled {
        pager.set_posting(true);
    }

    let pager = Arc::new(Mutex::new(pager));
    let swap = Arc::new(SwapContext::new(
        config.assay.python.clone(),
        std::time::Duration::from_secs(config.assay.probe_timeout_secs),
        ProfileStore::new(profiles_dir.clone()),
        config.tier.clone(),
    ));
    let memory = build_memory(&config.memory, &config.data_dir);
    let health_origin = native_basalt_origin(&config);
    let (bound_port, handle) = serve_daemon_with_gate(
        Arc::clone(&pager),
        config.port,
        swap,
        memory,
        resolved_passthrough(&config),
        Some(config.swap_gate(Some(health_origin))),
        config.http.clone(),
    );
    println!(
        "bloomery-daemon serving on 127.0.0.1:{bound_port} (native Basalt model {name}; data_dir={})",
        config.data_dir.display()
    );

    if config.assay.enabled {
        std::fs::create_dir_all(&profiles_dir)
            .unwrap_or_else(|e| fail(format!("failed to create profiles dir: {e}")));
        let models: Vec<String> = config.models.keys().cloned().collect();
        let g5_models: Vec<(String, bloomery_daemon::config::EnvelopeLens)> = config
            .models
            .iter()
            .filter(|(_, spec)| spec.g5_probe())
            .map(|(name, spec)| {
                let lens = spec
                    .envelope_lens()
                    .unwrap_or_else(|e| fail(format!("model {name:?}: {e}")));
                (name.clone(), lens)
            })
            .collect();
        let tier = config.tier.clone();
        let python = config.assay.python.clone();
        let post_pager = Arc::clone(&pager);
        let tasks_enabled = config.tasks_enabled;
        let codec_scratch_dir = config.data_dir.join("codec-probe");
        let probe_timeout = std::time::Duration::from_secs(config.assay.probe_timeout_secs);
        std::thread::spawn(move || {
            let runner = PostRunner::new(python, probe_timeout);
            match run_post(
                &post_pager,
                &runner,
                &models,
                bound_port,
                &tier,
                &profiles_dir,
            ) {
                Ok(()) => {
                    if should_run_codec_probe(true, tasks_enabled) {
                        if let Err(e) =
                            run_boot_codec_probe(&post_pager, &models, &codec_scratch_dir)
                        {
                            eprintln!(
                                "bloomery-daemon: codec probe could not record its result: {e}"
                            );
                        } else if let Err(e) =
                            run_boot_g5_probe(&post_pager, &g5_models, &codec_scratch_dir)
                        {
                            eprintln!(
                                "bloomery-daemon: G5 refusal probe could not record its result: {e}"
                            );
                        }
                    }
                }
                Err(e) => {
                    eprintln!("bloomery-daemon: POST could not record its result: {e}");
                }
            }
        });
    } else {
        let mut p = pager
            .lock()
            .unwrap_or_else(|_| fail("pager poisoned before boot completed"));
        p.journal_degraded("POST disabled by config".to_string())
            .unwrap_or_else(|e| fail(format!("failed to journal degraded boot: {e}")));
        if config.tasks_enabled {
            p.journal_degraded(POST_DISABLED_CODEC_SKIP_REASON.to_string())
                .unwrap_or_else(|e| fail(format!("failed to journal codec-probe skip: {e}")));
            if config.models.values().any(|spec| spec.g5_probe()) {
                p.journal_degraded(G5_POST_DISABLED_SKIP_REASON.to_string())
                    .unwrap_or_else(|e| fail(format!("failed to journal G5-probe skip: {e}")));
            }
        }
    }
    bloomery_daemon::stop::run_until_stopped(handle, &pager)
}

/// PIDs that may hold the Basalt pack right now: the child this daemon
/// spawned, whatever listens on Basalt's port, and their descendants. Both
/// are needed because a GPU swap replaces a spawned child with a detached
/// process on the same port. The child is not reaped while the substrate
/// holds it, so its PID cannot be reused by an unrelated process.
#[cfg(feature = "basalt")]
fn basalt_gpu_pids(child_pid: Option<u32>, listen_port: u16) -> Vec<u32> {
    let mut roots = bloomery_swap::proc::listener_pids(listen_port);
    roots.extend(child_pid);
    let mut pids = roots.clone();
    for root in roots {
        pids.extend(bloomery_swap::proc::descendants(root));
    }
    pids.sort_unstable();
    pids.dedup();
    pids
}

/// Sum of `nvidia-smi` process memory for `pids`. Empty or a failed sample
/// is `None`, never a confident zero for a process we could not name.
#[cfg(feature = "basalt")]
fn sum_process_vram_bytes<R>(run: R, pids: &[u32]) -> Option<u64>
where
    R: Fn(&str, &[&str]) -> std::io::Result<String> + Copy,
{
    if pids.is_empty() {
        return None;
    }
    let mut total = 0u64;
    for pid in pids {
        total = total.saturating_add(bloomery_core::vram::process_vram_bytes(run, *pid)?);
    }
    Some(total)
}
