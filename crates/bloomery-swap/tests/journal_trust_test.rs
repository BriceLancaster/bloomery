//! The restore journal can sit in `/tmp`, so it must not decide what runs.

use bloomery_swap::journal::{journal_path_for, read_journal, write_journal, RestoreJournal};
use bloomery_swap::{recover_abandoned, SwapConfig};
use std::fs;
use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::{Path, PathBuf};

fn scratch(tag: &str) -> PathBuf {
    let name = format!("bloomery-swap-trust-{tag}-{}", std::process::id());
    let dir = std::env::temp_dir().join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn config(dir: &Path) -> SwapConfig {
    SwapConfig {
        basalt_port: 1,
        comfy_port: 1,
        basalt_launcher: dir.join("configured.sh"),
        basalt_log: dir.join("basalt.log"),
        lock_path: dir.join("swap.lock"),
        ready_wait_secs: 1,
        ..SwapConfig::default()
    }
}

fn owed(cfg: &SwapConfig) -> RestoreJournal {
    RestoreJournal::from_config(cfg, true, false)
}

#[test]
fn a_launcher_named_only_by_the_journal_is_not_run() {
    let dir = scratch("launcher");
    let marker = dir.join("ran");
    let planted = dir.join("planted.sh");
    fs::write(&planted, format!("#!/bin/sh\ntouch {}\n", marker.display())).unwrap();
    fs::set_permissions(&planted, fs::Permissions::from_mode(0o755)).unwrap();
    let cfg = config(&dir);
    let mut journal = owed(&cfg);
    journal.basalt_launcher = planted;
    write_journal(&journal_path_for(&cfg), &journal).unwrap();

    let err = recover_abandoned(&cfg).expect_err("launcher mismatch");

    assert!(err.to_string().contains("not running it"), "{err}");
    assert!(!marker.exists());
    assert!(journal_path_for(&cfg).exists(), "the restore stays owed");
}

#[test]
fn a_journal_others_can_write_is_refused() {
    let dir = scratch("mode");
    let cfg = config(&dir);
    let path = journal_path_for(&cfg);
    write_journal(&path, &owed(&cfg)).unwrap();
    assert!(read_journal(&path).unwrap().is_some());
    fs::set_permissions(&path, fs::Permissions::from_mode(0o666)).unwrap();
    assert!(read_journal(&path).is_err());
}

#[test]
fn a_symlinked_journal_is_refused() {
    let dir = scratch("symlink");
    let cfg = config(&dir);
    let real = dir.join("elsewhere.json");
    write_journal(&real, &owed(&cfg)).unwrap();
    symlink(&real, journal_path_for(&cfg)).unwrap();
    assert!(read_journal(&journal_path_for(&cfg)).is_err());
}

#[test]
fn the_journal_is_written_private_and_not_through_a_planted_symlink() {
    let dir = scratch("write");
    let cfg = config(&dir);
    let path = journal_path_for(&cfg);
    let victim = dir.join("victim");
    fs::write(&victim, "keep").unwrap();
    symlink(&victim, path.with_extension("restore.tmp")).unwrap();

    write_journal(&path, &owed(&cfg)).unwrap();

    assert_eq!(fs::read_to_string(&victim).unwrap(), "keep");
    assert_eq!(
        fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o600
    );
}

#[test]
fn an_explicit_config_path_is_kept_for_the_watchdog() {
    let dir = scratch("config");
    let path = dir.join("swap.toml");
    fs::write(&path, "").unwrap();
    assert_eq!(
        SwapConfig::load(Some(&path)).unwrap().config_path,
        Some(path)
    );
}
