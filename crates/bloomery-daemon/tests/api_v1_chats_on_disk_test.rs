//! Finished `/v1` chats that wait in a folder on disk (`pager::chat_disk`).
//!
//! As in `api_v1_chats_in_ram_test.rs`, the card holds one context, a token
//! takes one byte, and the tokens are the bytes of what was sent. GPU-free.

mod common;

use std::path::PathBuf;
use std::sync::Mutex;

use bloomery_core::journal::{replay, Event, PagerOpKind};
use bloomery_daemon::pager::Pager;
use bloomery_daemon::test_support::dispatch_v1_fake;
use bloomery_substrate::fake::FakeSubstrate;
use common::pager::{fresh_dir, meta, pager_in, write_gguf};
use common::pager_weights::MIB;
use serde_json::{json, Value};

struct Daemon {
    pager: Mutex<Pager<FakeSubstrate>>,
    /// Where the chats go, and where agents' images go.
    chats: PathBuf,
    images: PathBuf,
    journal: PathBuf,
}

/// Model `m`, and `limit` bytes for chats in a folder that is there if
/// `is_there`.
fn daemon(name: &str, limit: u64, is_there: bool) -> Daemon {
    let dir = fresh_dir(&format!("bloomery-chats-on-disk-{name}"));
    let chats = dir.join("second-drive").join("chats");
    if is_there {
        std::fs::create_dir_all(&chats).unwrap();
    }
    start(dir, limit)
}

fn start(dir: PathBuf, limit: u64) -> Daemon {
    let chats = dir.join("second-drive").join("chats");
    let (mut p, journal, _) = pager_in(&dir, 60, Some(150 * MIB));
    p.set_ctx_overhead_bytes(100 * MIB);
    p.set_kept_chats(4);
    let is_there = chats.is_dir();
    let trouble = p.set_chat_disk(&chats, limit, 0).unwrap();
    assert_eq!(trouble.is_none(), is_there, "{trouble:?}");
    let s = p.substrate_mut();
    s.enable_token_log(true);
    s.set_chat_format(true);
    s.set_replaces(true, true);
    s.stream_images();
    let gguf = write_gguf(&dir, "m.gguf", b"m");
    p.register_model("m", &gguf, meta(1), None).unwrap();
    p.set_kv_per_token_bytes("m", Some(1)).unwrap();
    Daemon {
        pager: Mutex::new(p),
        chats,
        images: dir.join("img"),
        journal,
    }
}

fn files(dir: &std::path::Path) -> Vec<PathBuf> {
    let entries = std::fs::read_dir(dir).unwrap();
    entries.map(|e| e.unwrap().path()).collect()
}

impl Daemon {
    fn pager(&self) -> std::sync::MutexGuard<'_, Pager<FakeSubstrate>> {
        self.pager.lock().unwrap()
    }

    /// Turn `turn` of chat `name`, which opens with 500 bytes of its own and
    /// gets `more` with each turn. Returns how much of it was there already.
    fn say(&self, name: &str, turn: usize, more: &str) -> u64 {
        let mut messages = vec![json!({"role": "user", "content": name.repeat(500)})];
        for n in 1..=turn {
            messages.push(json!({"role": "assistant", "content": "ok"}));
            messages.push(json!({"role": "user", "content": format!("{n}{more}")}));
        }
        let body = json!({"model": "m", "messages": messages, "max_tokens": 16}).to_string();
        let path = "/v1/chat/completions";
        let (status, answer) = dispatch_v1_fake(&self.pager, "POST", path, &body, None);
        assert_eq!(status, 200, "{answer}");
        let answer: Value = serde_json::from_str(&answer).unwrap();
        let details = &answer["usage"]["prompt_tokens_details"];
        details["cached_tokens"].as_u64().unwrap()
    }

    /// The sizes of what was saved, each with where it went.
    fn saves(&self) -> Vec<(u64, String)> {
        let events = replay(&self.journal).unwrap().into_iter();
        let saves = events.filter_map(|e| match e {
            Event::PagerOp {
                op: PagerOpKind::EvictSave,
                bytes,
                image_tier,
                ..
            } => Some((bytes, image_tier)),
            _ => None,
        });
        saves.collect()
    }

    fn degraded(&self) -> Vec<String> {
        let events = replay(&self.journal).unwrap().into_iter();
        let said = events.filter_map(|e| match e {
            Event::Degraded { reason, .. } => reason.contains("finished chat").then_some(reason),
            _ => None,
        });
        said.collect()
    }
}

#[test]
fn chats_wait_in_their_folder_and_nowhere_else() {
    let d = daemon("turns", u64::MAX, true);
    for name in ["a", "b", "c"] {
        assert_eq!(d.say(name, 0, ""), 0);
    }
    for turn in 1..=3 {
        for name in ["a", "b", "c"] {
            let cached = d.say(name, turn, "");
            assert!(cached >= 500, "{name} {turn}: {cached}");
        }
    }
    assert!(d.saves().iter().all(|(_, tier)| tier == "chat-disk"));
    let calls = d.pager().substrate().calls().to_vec();
    assert!(!calls.iter().any(|c| c.starts_with("save_state")), "in RAM");
    assert_eq!(files(&d.images).len(), 0);
    assert_eq!(
        files(&d.chats).len(),
        3,
        "the one on the card keeps its own"
    );
    use std::os::unix::fs::PermissionsExt;
    for file in files(&d.chats) {
        let mode = file.metadata().unwrap().permissions().mode();
        assert_eq!(mode & 0o077, 0, "nobody else reads them");
    }
}

/// An image holds the beginning of a chat that only grew.
#[test]
fn a_chat_that_grew_little_is_not_written_again() {
    let d = daemon("growth", u64::MAX, true);
    d.say("a", 0, "");
    d.say("b", 0, "");
    // Some 40 bytes, and 1/8 of what the image holds is over 60.
    assert!(d.say("a", 1, "") >= 500);
    assert!(d.say("b", 1, "") >= 500);
    let sizes: Vec<_> = d.saves().into_iter().map(|(bytes, _)| bytes > 0).collect();
    assert_eq!(sizes, [true, true, false]);

    // A second turn makes it more, and it is.
    assert!(d.say("a", 2, "") >= 500);
    d.say("b", 2, "");
    let (bytes, _) = d.saves().pop().unwrap();
    assert!(bytes > 600, "{bytes}");
    assert!(d.say("a", 3, "") >= 600);
}

#[test]
fn the_oldest_chats_make_room_for_new_ones() {
    // Two chats of about 540 bytes.
    let d = daemon("limit", 1_200, true);
    for name in ["a", "b", "c", "d"] {
        d.say(name, 0, "");
    }
    assert_eq!(files(&d.chats).len(), 2);
    assert_eq!(d.say("a", 1, ""), 0, "it was the oldest");

    let d = daemon("none", 300, true);
    d.say("a", 0, "");
    d.say("b", 0, "");
    assert!(d.saves().is_empty() && files(&d.chats).is_empty());
}

/// A drive that is not mounted leaves no folder, and the chats stay away from
/// the drive that is there.
#[test]
fn without_the_folder_chats_are_read_again_and_written_nowhere() {
    let d = daemon("missing", u64::MAX, false);
    for turn in 0..3 {
        for name in ["a", "b"] {
            assert_eq!(d.say(name, turn, ""), 0);
        }
    }
    assert!(!d.chats.exists(), "nobody made it");
    assert!(d.saves().is_empty());
    assert_eq!(files(&d.images).len(), 0);
    let said = d.degraded();
    assert_eq!(said.len(), 1, "once: {said:?}");
    assert!(said[0].contains("second-drive") && said[0].contains("No such file"));

    // It is mounted while the daemon runs, and goes away again.
    std::fs::create_dir_all(&d.chats).unwrap();
    d.say("a", 3, "");
    d.say("b", 3, "");
    assert!(d.say("a", 4, "") >= 500);
    std::fs::remove_dir_all(d.chats.parent().unwrap()).unwrap();
    d.say("b", 4, "");
    d.say("a", 5, "");
    assert!(!d.chats.exists());
    assert_eq!(d.degraded().last(), said.last());
    let calls = d.pager().substrate().calls().to_vec();
    assert!(!calls.iter().any(|c| c.starts_with("save_state")), "in RAM");
}

#[test]
fn a_disk_that_fails_is_left_alone_for_a_while() {
    use std::sync::atomic::{AtomicU64, Ordering};
    let d = daemon("failing", u64::MAX, true);
    let clock = std::sync::Arc::new(AtomicU64::new(1));
    let now = std::sync::Arc::clone(&clock);
    d.pager()
        .set_clock(Box::new(move || now.load(Ordering::SeqCst)));
    d.say("a", 0, "");
    d.pager()
        .substrate_mut()
        .fail_next_save_state("no space left");
    d.say("b", 0, "");
    d.say("c", 0, "");
    assert!(d.saves().is_empty() && files(&d.chats).is_empty());
    assert_eq!(d.degraded().len(), 1, "{:?}", d.degraded());
    assert!(d.degraded()[0].contains("no space left"));
    clock.store(600_002, Ordering::SeqCst);
    d.say("d", 0, "");
    assert!(d.say("c", 1, "") >= 500);
}

#[test]
fn what_a_killed_daemon_left_is_removed_and_nothing_else() {
    let d = daemon("killed", u64::MAX, true);
    d.say("a", 0, "");
    d.say("b", 0, "");
    let left = files(&d.chats);
    assert_eq!(left.len(), 1);
    let (dir, chats) = (d.images.parent().unwrap().to_path_buf(), d.chats.clone());
    std::fs::write(chats.join("holiday.jpg"), b"mine").unwrap();

    // A second daemon on the same folder keeps its hands off.
    let other = fresh_dir("bloomery-chats-on-disk-second");
    let (mut p, _, _) = pager_in(&other, 4, Some(150 * MIB));
    let trouble = p.set_chat_disk(&chats, u64::MAX, 0).unwrap();
    assert!(trouble.unwrap().contains("another daemon uses it"));
    assert!(left[0].exists());

    // As after a kill, nothing of the first one cleans up.
    let Daemon { pager, .. } = d;
    std::mem::forget(pager);
    std::fs::rename(&chats, dir.join("kept")).unwrap();
    std::fs::create_dir(&chats).unwrap();
    for file in files(&dir.join("kept")) {
        std::fs::rename(&file, chats.join(file.file_name().unwrap())).unwrap();
    }
    assert_eq!(files(&chats).len(), 2);
    let (mut p, _, _) = pager_in(&other, 4, Some(150 * MIB));
    assert_eq!(p.set_chat_disk(&chats, u64::MAX, 0).unwrap(), None);
    assert_eq!(files(&chats), [chats.join("holiday.jpg")]);
}

/// Agents stay where they were: in RAM, and then in the daemon's own folder.
#[test]
fn agents_do_not_go_to_the_folder_for_chats() {
    let d = daemon("agents", u64::MAX, true);
    d.pager().set_time_share_quantum_ms(0);
    d.pager().set_image_ram_bytes(0);
    let id = {
        let mut p = d.pager();
        let id = p.create_agent("m", 100, Some(1024), 10_000).unwrap().id;
        p.infer(&id, &"a".repeat(400), 8, None).unwrap();
        id
    };
    d.say("b", 0, "");
    assert_eq!((files(&d.images).len(), files(&d.chats).len()), (1, 0));
    d.pager().infer(&id, "still there?", 8, None).unwrap();
    assert_eq!((files(&d.images).len(), files(&d.chats).len()), (0, 1));
}

#[test]
fn a_clean_stop_leaves_nothing() {
    let d = daemon("stop", u64::MAX, true);
    for (name, turn) in [("a", 0), ("b", 0), ("a", 1)] {
        d.say(name, turn, "");
    }
    assert_eq!(files(&d.chats).len(), 2);
    d.pager().release_gpu().unwrap();
    assert_eq!(files(&d.chats).len(), 0);
}
