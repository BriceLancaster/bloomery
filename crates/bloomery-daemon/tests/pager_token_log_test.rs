//! A token log beside each KV image: when the image is lost or rejected, the
//! pager re-prefills the logged tokens instead of starting the agent cold.
//!
//! GPU-free: `FakeSubstrate::enable_token_log` makes the fake keep a log the
//! way the llama backend does (one "token" per history byte), so a
//! re-prefill is visible as the conversation's history coming back.

mod common;

use bloomery_core::journal::{replay, Event};
use bloomery_daemon::pager::*;
use bloomery_substrate::STATE_SIZE_MISMATCH;
use common::pager::{fresh_dir, meta, pager_in, write_gguf};

const MIB: u64 = 1024 * 1024;

fn setup(
    name: &str,
    token_log: bool,
) -> (
    bloomery_daemon::pager::Pager<bloomery_substrate::fake::FakeSubstrate>,
    std::path::PathBuf,
    std::path::PathBuf,
    String,
) {
    let dir = fresh_dir(name);
    let (mut p, jpath, imgdir) = pager_in(&dir, 4, Some(4096 * MIB));
    p.substrate_mut().enable_token_log(token_log);
    let gguf = write_gguf(&dir, "qwen.gguf", b"weights");
    p.register_model("qwen", &gguf, meta(100 * MIB), None)
        .unwrap();
    let a = p.create_agent("qwen", 100, Some(1024), 10_000).unwrap();
    p.infer(&a.id, "remember the number 42", 8, None).unwrap();
    p.suspend(&a.id).unwrap();
    (p, jpath, imgdir, a.id)
}

fn spilled(imgdir: &std::path::Path, ext: &str) -> std::path::PathBuf {
    std::fs::read_dir(imgdir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.extension().is_some_and(|x| x == ext))
        .unwrap_or_else(|| panic!("no .{ext} file in {}", imgdir.display()))
}

/// The newest context's history, i.e. what the agent's cache holds now.
fn resident_history(p: &Pager<bloomery_substrate::fake::FakeSubstrate>) -> String {
    let last_ctx = p
        .substrate()
        .calls()
        .iter()
        .rev()
        .find_map(|c| c.strip_prefix("create_context:c"))
        .unwrap()
        .parse()
        .unwrap();
    p.substrate().ctx_history(last_ctx).unwrap().to_string()
}

fn degraded_mentions(jpath: &std::path::Path, needle: &str) -> bool {
    replay(jpath)
        .unwrap()
        .iter()
        .any(|e| matches!(e, Event::Degraded { reason } if reason.contains(needle)))
}

#[test]
fn the_token_log_is_spilled_beside_the_image() {
    let (_p, _, imgdir, id) = setup("bloomery-toklog-spilled", true);
    let log = spilled(&imgdir, "toklog");
    assert!(log
        .file_name()
        .unwrap()
        .to_string_lossy()
        .starts_with(&format!("{id}.")));
    let bytes = std::fs::read(&log).unwrap();
    assert_eq!(bytes.len(), "remember the number 42".len() * 4);
}

/// A good image restores as before, with no re-prefill.
#[test]
fn a_good_image_restores_without_a_re_prefill() {
    let (mut p, _, _, id) = setup("bloomery-toklog-good", true);
    p.resume(&id).unwrap();
    assert!(!p
        .substrate()
        .calls()
        .iter()
        .any(|c| c.starts_with("prefill")));
    assert_eq!(resident_history(&p), "remember the number 42");
}

/// A corrupt spilled image comes back warm from the log.
#[test]
fn a_corrupt_image_is_rebuilt_from_the_token_log() {
    let (mut p, jpath, imgdir, id) = setup("bloomery-toklog-corrupt", true);
    let image = spilled(&imgdir, "kvimg");
    std::fs::write(&image, b"short").unwrap();
    p.resume(&id).unwrap();
    assert!(p
        .substrate()
        .calls()
        .iter()
        .any(|c| c.starts_with("prefill")));
    assert_eq!(resident_history(&p), "remember the number 42");
    assert!(degraded_mentions(&jpath, "re-prefilled 22 tokens"));
}

/// An image whose file is gone (an NVMe read that failed) is rebuilt too.
#[test]
fn a_missing_image_file_is_rebuilt_from_the_token_log() {
    let (mut p, jpath, imgdir, id) = setup("bloomery-toklog-missing", true);
    std::fs::remove_file(spilled(&imgdir, "kvimg")).unwrap();
    p.resume(&id).unwrap();
    assert_eq!(resident_history(&p), "remember the number 42");
    assert!(degraded_mentions(&jpath, "image missing"));
}

/// An image the substrate rejects as no longer fitting is rebuilt on the
/// fresh context, instead of the cold start it used to be.
#[test]
fn an_invalidated_image_is_rebuilt_from_the_token_log() {
    let (mut p, jpath, _, id) = setup("bloomery-toklog-invalidated", true);
    p.substrate_mut()
        .fail_next_load_state(&format!("state {STATE_SIZE_MISMATCH}: shape changed"));
    p.resume(&id).unwrap();
    assert_eq!(resident_history(&p), "remember the number 42");
    assert!(degraded_mentions(&jpath, "image invalidated"));
    assert!(degraded_mentions(&jpath, "re-prefilled"));
}

/// Control: with no token log the same corruption is a cold start, exactly
/// as before.
#[test]
fn without_a_token_log_a_corrupt_image_is_still_a_cold_start() {
    let (mut p, jpath, imgdir, id) = setup("bloomery-toklog-off", false);
    assert!(std::fs::read_dir(&imgdir).unwrap().all(|e| e
        .unwrap()
        .path()
        .extension()
        .is_none_or(|x| x != "toklog")));
    std::fs::write(spilled(&imgdir, "kvimg"), b"short").unwrap();
    p.resume(&id).unwrap();
    assert_eq!(resident_history(&p), "");
    assert!(degraded_mentions(&jpath, "corrupt image"));
    assert!(!degraded_mentions(&jpath, "re-prefilled"));
}

/// A later save replaces the log: the newest image and the newest log
/// always describe the same conversation.
#[test]
fn each_save_replaces_the_log() {
    let (mut p, _, imgdir, id) = setup("bloomery-toklog-replaced", true);
    p.infer(&id, "and 7", 8, None).unwrap();
    p.suspend(&id).unwrap();
    std::fs::write(spilled(&imgdir, "kvimg"), b"short").unwrap();
    p.resume(&id).unwrap();
    assert_eq!(resident_history(&p), "remember the number 42\nand 7");
}
