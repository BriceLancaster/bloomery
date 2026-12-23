use bloomery_swap::config::SwapConfig;
use bloomery_swap::live::{install_abort_handler, LiveHost};
use bloomery_swap::lock::SwapLock;
use bloomery_swap::mcp::serve_stdio;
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
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--mcp" => mcp = true,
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

    if mcp {
        std::process::exit(serve_stdio(cfg));
    }
    if prompts.is_empty() {
        eprintln!("bloomery-swap: at least one --prompt is required");
        std::process::exit(2);
    }

    let abort = Arc::new(AtomicBool::new(false));
    install_abort_handler(Arc::clone(&abort));
    let _lock = match SwapLock::acquire(&cfg.lock_path) {
        Ok(lock) => lock,
        Err(err) => {
            eprintln!("bloomery-swap: {err}");
            std::process::exit(1);
        }
    };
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
                    "images": images,
                    "restored_basalt": outcome.restored_basalt
                })
            );
        }
        Err(err) => {
            eprintln!("bloomery-swap: {err}");
            std::process::exit(1);
        }
    }
}

fn print_help() {
    println!(
        "bloomery-swap: hand the GPU from Basalt to ComfyUI, generate images, restore Basalt

Usage:
  bloomery-swap --prompt <text> [--prompt <text> ...]
  bloomery-swap --mcp
  bloomery-swap --config <path> --prompt <text>

The supervisor runs outside Basalt. Paths and ports default to Brice's PC
and can be overridden in ~/.config/bloomery/swap.toml or BLOOMERY_SWAP_* env vars."
    );
}
