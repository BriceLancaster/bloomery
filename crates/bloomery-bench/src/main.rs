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

//! `bloomery-bench` — the G2 instrument.
//!
//! ```text
//! bloomery-bench switch --daemon http://127.0.0.1:8181 --model qwen \
//!                       --agents 4 --rounds 13 --window 2048 [--cold | --disk]
//! bloomery-bench report --journal <data_dir>/journal/boot-<ts>.jsonl
//! ```
//!
//! `switch` drives the daemon and produces nothing but progress on stdout;
//! `report` reads the journal the daemon wrote and prints the gate document.
//! They are deliberately separate runs over a durable artifact, so the numbers
//! can be recomputed later — and by anyone else — from the same file.

use std::path::PathBuf;
use std::process::ExitCode;

use bloomery_bench::http::Client;
use bloomery_bench::pressure::Class;
use bloomery_bench::report::{compute_report, report_json};
use bloomery_bench::switch::{self, SwitchOpts};

const USAGE: &str = "usage:
  bloomery-bench switch --daemon <url> --model <name> --agents <n> --rounds <r> \
--window <tokens>
                        --journal <path> [--cold | --disk] [--prime-chars <n>] [--max-tokens <n>]
  bloomery-bench report --journal <path>

  --disk is for an engine that keeps its images on the disk (Basalt).

  --journal is the daemon's journal for this boot (<data_dir>/journal/boot-<ts>.jsonl).
  `switch` reads it to check the run actually produced the switches its pressure
  arithmetic predicted; `report` reads it to compute the gate numbers.";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match dispatch(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("bloomery-bench: {e}");
            ExitCode::FAILURE
        }
    }
}

fn dispatch(args: &[String]) -> Result<(), String> {
    match args.first().map(String::as_str) {
        Some("switch") => run_switch(&args[1..]),
        Some("report") => run_report(&args[1..]),
        Some(other) => Err(format!("unknown subcommand {other:?}\n{USAGE}")),
        None => Err(format!("missing subcommand\n{USAGE}")),
    }
}

fn run_switch(args: &[String]) -> Result<(), String> {
    let opts = SwitchOpts {
        model: required(args, "--model")?.to_string(),
        agents: parse(args, "--agents")?,
        rounds: parse(args, "--rounds")?,
        window: parse(args, "--window")?,
        class: class(args)?,
        prime_chars: optional(args, "--prime-chars")?.unwrap_or(3000),
        max_tokens: optional(args, "--max-tokens")?.unwrap_or(8),
        journal: PathBuf::from(required(args, "--journal")?),
    };
    let client = Client::new(required(args, "--daemon")?)?;
    println!(
        "class={} agents={} rounds={} window={} prime_chars={} max_tokens={}",
        opts.class.name(),
        opts.agents,
        opts.rounds,
        opts.window,
        opts.prime_chars,
        opts.max_tokens
    );
    let observed = switch::run(&client, &opts)?;
    println!(
        "done: this run added {} switch samples to {} (warm {} + cold {}, {} of these with the weights resident)",
        observed.total(),
        opts.journal.display(),
        observed.warm,
        observed.cold,
        observed.disk
    );
    Ok(())
}

fn run_report(args: &[String]) -> Result<(), String> {
    let path = PathBuf::from(required(args, "--journal")?);
    let events = bloomery_core::journal::replay(&path)
        .map_err(|e| format!("replaying {}: {e}", path.display()))?;
    let json = report_json(&compute_report(&events));
    println!(
        "{}",
        serde_json::to_string_pretty(&json).map_err(|e| format!("serializing report: {e}"))?
    );
    Ok(())
}

fn value<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .map(String::as_str)
}

fn class(args: &[String]) -> Result<Class, String> {
    match (flag(args, "--cold"), flag(args, "--disk")) {
        (false, false) => Ok(Class::Warm),
        (true, false) => Ok(Class::Cold),
        (false, true) => Ok(Class::Disk),
        (true, true) => Err(format!("--cold and --disk are two runs\n{USAGE}")),
    }
}

fn flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn required<'a>(args: &'a [String], name: &str) -> Result<&'a str, String> {
    value(args, name).ok_or_else(|| format!("missing required {name}\n{USAGE}"))
}

fn parse<T: std::str::FromStr>(args: &[String], name: &str) -> Result<T, String>
where
    T::Err: std::fmt::Display,
{
    let raw = required(args, name)?;
    raw.parse()
        .map_err(|e| format!("{name} {raw:?} is not a valid value: {e}"))
}

fn optional<T: std::str::FromStr>(args: &[String], name: &str) -> Result<Option<T>, String>
where
    T::Err: std::fmt::Display,
{
    match value(args, name) {
        None => Ok(None),
        Some(raw) => raw
            .parse()
            .map(Some)
            .map_err(|e| format!("{name} {raw:?} is not a valid value: {e}")),
    }
}
