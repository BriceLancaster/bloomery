use bloomery_swap::config::SwapConfig;
use bloomery_swap::error::SwapError;
use bloomery_swap::live::{install_abort_handler, LiveHost};
use bloomery_swap::lock::SwapLock;
use bloomery_swap::mcp::serve_stdio;
use bloomery_swap::recover::{
    clear_watchdog_record, recover_abandoned, recover_abandoned_locked, wait_for_restore_watch,
    WatchEnd,
};
use bloomery_swap::swap::run_swap;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print_help();
        return;
    }
    let mut config_path = None;
    let mut prompts = Vec::new();
    let mut mcp = false;
    let mut recover = false;
    let mut video = false;
    let mut image: Option<PathBuf> = None;
    let mut extend: Option<PathBuf> = None;
    let mut watch_restore: Option<(PathBuf, u32, String)> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--mcp" => mcp = true,
            "--recover" => recover = true,
            "--video" => video = true,
            "--image" => {
                i += 1;
                let Some(path) = args.get(i) else {
                    eprintln!("bloomery-swap: --image requires a path");
                    std::process::exit(2);
                };
                image = Some(PathBuf::from(path));
            }
            "--extend" => {
                i += 1;
                let Some(path) = args.get(i) else {
                    eprintln!("bloomery-swap: --extend requires a path");
                    std::process::exit(2);
                };
                extend = Some(PathBuf::from(path));
            }
            "--watch-restore" => {
                i += 1;
                let Some(path) = args.get(i) else {
                    eprintln!("bloomery-swap: --watch-restore requires a journal path, pid, and start time");
                    std::process::exit(2);
                };
                i += 1;
                let Some(pid) = args.get(i).and_then(|p| p.parse().ok()) else {
                    eprintln!("bloomery-swap: --watch-restore requires a journal path, pid, and start time");
                    std::process::exit(2);
                };
                i += 1;
                let Some(starttime) = args.get(i) else {
                    eprintln!("bloomery-swap: --watch-restore requires a journal path, pid, and start time");
                    std::process::exit(2);
                };
                watch_restore = Some((PathBuf::from(path), pid, starttime.clone()));
            }
            "--config" => {
                i += 1;
                let Some(path) = args.get(i) else {
                    eprintln!("bloomery-swap: --config requires a path");
                    std::process::exit(2);
                };
                config_path = Some(PathBuf::from(path));
            }
            "--prompt" => {
                i += 1;
                let Some(prompt) = args.get(i) else {
                    eprintln!("bloomery-swap: --prompt requires a value");
                    std::process::exit(2);
                };
                prompts.push(prompt.clone());
            }
            other if other.starts_with('-') => {
                eprintln!("bloomery-swap: unknown argument {other}");
                std::process::exit(2);
            }
            other => prompts.push(other.to_string()),
        }
        i += 1;
    }

    let cfg = match SwapConfig::load(config_path.as_ref()) {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("bloomery-swap: {err}");
            std::process::exit(2);
        }
    };

    if let Some((journal, pid, starttime)) = watch_restore {
        let end = wait_for_restore_watch(&journal, pid, &starttime);
        clear_watchdog_record(&journal);
        if end == WatchEnd::JournalCleared {
            std::process::exit(0);
        }
        let lock_path = journal.with_extension("lock");
        match bloomery_swap::recover_abandoned_at(&lock_path, &cfg) {
            Ok(_) => std::process::exit(0),
            Err(err) => {
                eprintln!("bloomery-swap: restore after crash failed: {err}");
                std::process::exit(1);
            }
        }
    }
    if recover {
        match recover_abandoned(&cfg) {
            Ok(true) => {
                println!("{}", serde_json::json!({ "restored_basalt": true }));
            }
            Ok(false) => {
                println!("{}", serde_json::json!({ "restored_basalt": false }));
            }
            Err(err) => {
                eprintln!("bloomery-swap: {err}");
                std::process::exit(1);
            }
        }
        return;
    }
    if mcp {
        std::process::exit(serve_stdio(cfg));
    }
    if prompts.is_empty() {
        eprintln!("bloomery-swap: at least one --prompt is required");
        std::process::exit(2);
    }
    for (name, given) in [("--image", image.is_some()), ("--extend", extend.is_some())] {
        if given && !video {
            eprintln!("bloomery-swap: {name} needs --video");
            std::process::exit(2);
        }
    }
    if image.is_some() && extend.is_some() {
        eprintln!("bloomery-swap: --image and --extend can't be used together");
        std::process::exit(2);
    }
    let cfg = if video {
        // The shell's folder is known here, so a relative path is fine.
        let absolute = |path: PathBuf| std::path::absolute(&path).unwrap_or(path);
        let set_up = match extend.map(absolute) {
            Some(video) => cfg.for_longer_video(&video),
            None => cfg.for_video(image.map(absolute).as_deref()),
        };
        match set_up {
            Ok(cfg) => cfg,
            Err(err) => {
                eprintln!("bloomery-swap: {err}");
                std::process::exit(2);
            }
        }
    } else {
        cfg
    };
    let output_key = cfg.media.output_key();

    let abort = Arc::new(AtomicBool::new(false));
    install_abort_handler(Arc::clone(&abort));
    let _lock = match SwapLock::acquire(&cfg.lock_path) {
        Ok(lock) => lock,
        Err(err) => {
            eprintln!("bloomery-swap: {err}");
            std::process::exit(1);
        }
    };
    if let Err(err) = recover_abandoned_locked(&cfg) {
        eprintln!("bloomery-swap: leftover restore failed: {err}");
        std::process::exit(1);
    }
    let mut host = LiveHost::new(cfg.clone(), abort);
    match run_swap(&mut host, &prompts, &cfg.policy()) {
        Ok(outcome) => {
            let images: Vec<String> = outcome
                .images
                .iter()
                .map(|p| p.display().to_string())
                .collect();
            println!(
                "{}",
                serde_json::json!({
                    output_key: images,
                    "restored_basalt": outcome.restored_basalt,
                    "restored_slots": outcome.restored_slots,
                    "slot_note": outcome.slot_note,
                    "saved_agents": outcome.saved_agents,
                    "agent_note": outcome.agent_note,
                })
            );
        }
        Err(SwapError::ComfyConflict { images }) => {
            if !images.is_empty() {
                let paths: Vec<String> = images.iter().map(|p| p.display().to_string()).collect();
                println!(
                    "{}",
                    serde_json::json!({
                        output_key: paths,
                        "restored_basalt": false,
                        "error": "ComfyUI is still running and holding the GPU; the inference engine was not restored. Close ComfyUI and the engine will be restored."
                    })
                );
            }
            eprintln!(
                "bloomery-swap: ComfyUI is still running and holding the GPU; the inference engine was not restored. Close ComfyUI and the engine will be restored."
            );
            std::process::exit(1);
        }
        Err(err) => {
            eprintln!("bloomery-swap: {err}");
            std::process::exit(1);
        }
    }
}

fn print_help() {
    println!(
        "bloomery-swap: hand the GPU from Basalt, llama.cpp, or Ollama to ComfyUI, generate images or a video, restore the engine

Usage:
  bloomery-swap --prompt <text> [--prompt <text> ...]
  bloomery-swap --video --prompt <text> [--image <picture>]
  bloomery-swap --video --prompt <text> --extend <video.mp4>
  bloomery-swap --mcp
  bloomery-swap --recover
  bloomery-swap --config <path> --prompt <text>

--video uses the workflows in [video.text], [video.picture] and [video.extend]
of swap.toml. With --image, the video starts from that picture. With --extend,
the new file is that video with a new part at its end; the old file stays.

The supervisor runs outside the inference engine. The default engine is Basalt.
Select llama.cpp or Ollama with [engine] kind in ~/.config/bloomery/swap.toml
or BLOOMERY_SWAP_ENGINE. Paths and ports default to Brice's PC
and can be overridden in swap.toml or BLOOMERY_SWAP_* env vars."
    );
}
