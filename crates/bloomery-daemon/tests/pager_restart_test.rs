//! Agents over a restart of the daemon (`pager::persist`). GPU-free, against
//! `FakeSubstrate`, whose tokens are the bytes of the conversation.
//!
//! A daemon ends without running any destructor. A pager dropped in a test
//! does run them, and they delete its images, so each "next start" here works
//! on a copy of the data that was made while the pager before it stood.

mod common;

use std::path::{Path, PathBuf};

use bloomery_core::journal::{replay, Event, Journal};
use bloomery_daemon::agents::ImageStore;
use bloomery_daemon::pager::*;
use bloomery_substrate::fake::FakeSubstrate;
use common::pager::{fresh_dir, meta, ok, write_gguf};
use serde_json::Value;

type Fake = Pager<FakeSubstrate>;

const TOKEN: u64 = 57_344;
const FACT: &str = "remember HERON";

/// What a start finds and how it is set up.
struct Start {
    dir: PathBuf,
    /// Room on the card, in tokens.
    room: u64,
    lists_tokens: bool,
    writes_files: bool,
    format: &'static str,
    model: &'static [u8],
    keep_days: u64,
}

impl Start {
    fn new(tag: &str) -> Start {
        Start {
            dir: fresh_dir(tag),
            room: 1_000,
            lists_tokens: true,
            writes_files: false,
            format: "engine 1",
            model: b"weights",
            keep_days: 30,
        }
    }

    /// The same data, as the next start finds it.
    fn next(&self) -> Start {
        let dir = self.dir.with_extension(format!(
            "{}x",
            self.dir.extension().map_or("", |e| e.to_str().unwrap())
        ));
        let _ = std::fs::remove_dir_all(&dir);
        for part in ["img", "agents"] {
            std::fs::create_dir_all(dir.join(part)).unwrap();
            for file in std::fs::read_dir(self.dir.join(part)).unwrap() {
                let file = file.unwrap();
                std::fs::copy(file.path(), dir.join(part).join(file.file_name())).unwrap();
            }
        }
        Start { dir, ..*self }
    }

    fn pager(&self) -> Fake {
        let journal = Journal::open(&self.dir.join("j.jsonl")).unwrap();
        let images = ImageStore::open(&self.dir.join("img")).unwrap();
        let mut fake = FakeSubstrate::new();
        (0..20).for_each(|_| fake.script_reply(ok("r")));
        fake.enable_token_log(self.lists_tokens);
        fake.set_image_format(self.format);
        if self.writes_files {
            fake.save_images_to_files();
        }
        let room = Some(self.room * TOKEN + 1);
        let mut p = Pager::new(fake, journal, images, Box::new(move || room));
        let gguf = write_gguf(&self.dir, "m.gguf", self.model);
        p.register_model("m", &gguf, meta(1), None).unwrap();
        p.keep_agents(&self.dir.join("agents"), self.keep_days)
            .unwrap();
        p
    }

    /// What the journal says that each agent came back from.
    fn restored(&self) -> Vec<String> {
        let events = replay(&self.dir.join("j.jsonl")).unwrap();
        let from = events.into_iter().filter_map(|e| match e {
            Event::AgentRestored { from, .. } => Some(from),
            _ => None,
        });
        from.collect()
    }

    fn file(&self, id: &str) -> PathBuf {
        self.dir.join("agents").join(format!("{id}.json"))
    }

    fn files(&self, part: &str) -> usize {
        std::fs::read_dir(self.dir.join(part)).unwrap().count()
    }
}

fn agent(p: &mut Fake) -> String {
    let id = p.create_agent("m", 70, None, 1_000).unwrap().id;
    p.infer(&id, FACT, 16, None).unwrap();
    id
}

fn history(p: &Fake) -> &str {
    let held = (1..20).rev().find_map(|c| p.substrate().ctx_history(c));
    held.unwrap()
}

fn called(p: &Fake, what: &str) -> bool {
    p.substrate().calls().iter().any(|c| c.starts_with(what))
}

fn is_lost(p: &mut Fake, id: &str) -> bool {
    match p.infer(id, "which word?", 16, None) {
        Ok(_) => false,
        Err(PagerError::AgentMemoryLost(_)) => true,
        Err(other) => panic!("{other:?}"),
    }
}

fn edit(file: &Path, change: impl Fn(&mut Value)) {
    let mut kept: Value = serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
    change(&mut kept);
    std::fs::write(file, kept.to_string()).unwrap();
}

#[test]
fn a_killed_daemons_agent_is_back_and_reads_its_tokens_again() {
    let first = Start::new("bloomery-restart-kill");
    let mut p = first.pager();
    let id = agent(&mut p);
    let before = p.status().agents;

    let second = first.next();
    let mut p = second.pager();
    assert_eq!(second.restored(), ["tokens"]);
    let after = p.status().agents;
    assert_eq!(after.len(), 1);
    let (was, is) = (&before[0], &after[0]);
    assert_eq!((&is.id, is.priority, is.state), (&id, 70, "suspended"));
    assert_eq!(is.window_tokens, was.window_tokens);
    assert_eq!(is.bound_by, was.bound_by);
    assert_eq!(is.kv_bytes, was.kv_bytes);
    assert_eq!((is.budget_granted, is.budget_spent), (1_000, 12));
    assert!(!is_lost(&mut p, &id));
    assert_eq!(history(&p), "remember HERON\nwhich word?");
    assert!(called(&p, "prefill"));

    // Its number is taken, also where ids do not tell the starts apart.
    assert_ne!(p.create_agent("m", 0, None, 10).unwrap().id, id);

    // And once more, with what was said since.
    let third = second.next();
    let mut p = third.pager();
    p.infer(&id, "sure?", 16, None).unwrap();
    assert_eq!(history(&p), "remember HERON\nwhich word?\nsure?");
}

/// Both for an engine that hands its images over and one that writes them.
#[test]
fn after_a_clean_stop_an_agent_comes_back_from_its_image() {
    for writes_files in [false, true] {
        let first = Start {
            writes_files,
            ..Start::new(&format!("bloomery-restart-stop-{writes_files}"))
        };
        let mut p = first.pager();
        let id = agent(&mut p);
        p.close();
        assert_eq!(first.files("img"), 1);

        let second = first.next();
        let mut p = second.pager();
        assert_eq!(second.restored(), ["image"]);
        assert!(!is_lost(&mut p, &id));
        assert_eq!(history(&p), "remember HERON\nwhich word?");
        assert!(called(&p, "load_state") && !called(&p, "prefill"));
        assert_eq!(second.files("img"), 0, "used, and so gone");
    }
}

/// An evicted agent's image can still be in RAM when the daemon stops.
#[test]
fn an_image_in_ram_is_written_at_a_stop() {
    let first = Start::new("bloomery-restart-ram");
    let mut p = first.pager();
    let id = agent(&mut p);
    let other = p.create_agent("m", 90, None, 1_000).unwrap().id;
    p.infer(&other, "hello", 16, None).unwrap();
    assert_eq!(first.files("img"), 0);
    p.close();
    assert_eq!(first.files("img"), 2);

    let second = first.next();
    let mut p = second.pager();
    assert_eq!(second.restored(), ["image", "image"]);
    p.remove_agent(&other, "test").unwrap();
    assert!(!is_lost(&mut p, &id));
    assert!(!called(&p, "prefill"));
}

#[test]
fn an_image_that_cannot_be_trusted_gives_way_to_the_tokens() {
    type Spoil = fn(&mut Start);
    let spoils: [(&str, Spoil); 3] = [
        ("build", |s| s.format = "engine 2"),
        ("short", |s| {
            let image = std::fs::read_dir(s.dir.join("img")).unwrap().next();
            std::fs::write(image.unwrap().unwrap().path(), "half").unwrap();
        }),
        ("missing", |s| {
            std::fs::remove_dir_all(s.dir.join("img")).unwrap()
        }),
    ];
    for (what, spoil) in spoils {
        let first = Start::new(&format!("bloomery-restart-spoiled-{what}"));
        let mut p = first.pager();
        let id = agent(&mut p);
        p.close();
        let mut second = first.next();
        spoil(&mut second);
        let mut p = second.pager();
        assert_eq!(second.restored(), ["tokens"], "{what}");
        assert_eq!(second.files("img"), 0, "{what}: of no more use");
        assert!(!is_lost(&mut p, &id), "{what}");
        assert_eq!(history(&p), "remember HERON\nwhich word?", "{what}");
        assert!(!called(&p, "load_state"), "{what}");
    }
}

/// The model file changed, or the engine lists no tokens and the daemon was
/// killed. The agent is told so once, not again after the next restart.
#[test]
fn a_conversation_that_cannot_come_back_is_said_to_be_lost_once() {
    for (what, lists_tokens, model) in [
        ("model", true, &b"other weights"[..]),
        ("tokens", false, &b"weights"[..]),
    ] {
        let first = Start {
            lists_tokens,
            ..Start::new(&format!("bloomery-restart-lost-{what}"))
        };
        let mut p = first.pager();
        let id = agent(&mut p);
        let second = Start {
            model,
            ..first.next()
        };
        let p = second.pager();
        assert_eq!(second.restored(), ["lost"], "{what}");
        assert!(p.status().agents[0].memory_lost);

        // Not told before the daemon ends again: it is still owed.
        let third = second.next();
        drop(p);
        let mut p = third.pager();
        assert!(is_lost(&mut p, &id), "{what}");

        let fourth = third.next();
        let mut p = fourth.pager();
        assert_eq!(fourth.restored(), ["nothing"], "{what}");
        assert!(!is_lost(&mut p, &id), "{what}");
        assert_eq!(history(&p), "which word?", "{what}");
    }
}

#[test]
fn only_agents_somebody_can_still_use_are_kept() {
    let first = Start::new("bloomery-restart-which");
    let mut p = first.pager();
    let removed = agent(&mut p);
    p.remove_agent(&removed, "test").unwrap();
    let paged_out = |p: &mut Fake| {
        let id = agent(p);
        p.suspend(&id).unwrap();
        id
    };
    let old = paged_out(&mut p);
    let elsewhere = paged_out(&mut p);
    let newer = paged_out(&mut p);
    let used = agent(&mut p);
    assert_eq!(first.files("agents"), 4);

    let second = first.next();
    edit(&second.file(&old), |a| {
        a["last_used"] = (a["last_used"].as_u64().unwrap() - 31 * 86_400).into();
    });
    edit(&second.file(&elsewhere), |a| a["model"] = "gone".into());
    edit(&second.file(&newer), |a| a["version"] = 99.into());
    std::fs::write(second.file("broken"), "{").unwrap();
    let p = second.pager();
    let back: Vec<_> = p.status().agents.into_iter().map(|a| a.id).collect();
    assert_eq!(back, [used]);
    // The forgotten one is gone. The rest may yet find their model or daemon.
    assert!(!second.file(&old).exists());
    assert!(second.file(&elsewhere).exists() && second.file(&newer).exists());
}

/// A larger budget outlives the daemon. Being saved by one that stops is not
/// a use, or an agent nobody wants would never get old.
#[test]
fn a_restart_changes_neither_the_budget_nor_when_an_agent_was_used() {
    let first = Start::new("bloomery-restart-roster");
    let mut p = first.pager();
    let id = agent(&mut p);
    assert_eq!(p.top_up_budget(&id, 500).unwrap().granted(), 1_500);
    p.age_agent(&id, 29 * 86_400);
    let was = p.status().agents[0].last_used;
    p.close();

    let second = first.next();
    let p = second.pager();
    let agent = &p.status().agents[0];
    assert_eq!((agent.budget_granted, agent.last_used), (1_500, was));
    assert_eq!(p.unused_agents(29 * 86_400)[0].id, id);
}

#[test]
fn with_no_days_an_agent_ends_with_its_daemon() {
    let first = Start::new("bloomery-restart-off");
    let mut p = first.pager();
    agent(&mut p);
    p.close();
    let second = Start {
        keep_days: 0,
        ..first.next()
    };
    let mut p = second.pager();
    assert!(p.status().agents.is_empty());
    agent(&mut p);
    p.close();
    assert_eq!((second.files("agents"), second.files("img")), (0, 0));
}

/// A second daemon on the same data must not take the first one's agents.
#[test]
fn a_running_daemons_agents_are_left_alone() {
    let first = Start::new("bloomery-restart-two");
    let mut p = first.pager();
    let id = agent(&mut p);
    p.suspend(&id).unwrap();
    let mut other = first.pager();
    assert!(other.status().agents.is_empty());
    agent(&mut other);
    assert_eq!((first.files("agents"), first.files("img")), (1, 1));
    assert!(!is_lost(&mut p, &id));
}

/// A window that filled the card can never be placed again once the card has
/// a little less room, so the agent gets the one that fits now.
#[test]
fn a_window_too_large_for_the_card_now_is_made_to_fit() {
    let first = Start::new("bloomery-restart-window");
    let mut p = first.pager();
    let id = agent(&mut p);
    assert_eq!(p.status().agents[0].window_tokens, 1_000);
    for (room, window) in [(990, 990), (4_000, 1_000)] {
        let second = Start {
            room,
            ..first.next()
        };
        let mut p = second.pager();
        assert_eq!(p.status().agents[0].window_tokens, window);
        assert!(!is_lost(&mut p, &id));
    }
}

/// A full disk is no reason to refuse a request.
#[test]
fn an_agent_that_cannot_be_written_down_still_works() {
    let first = Start::new("bloomery-restart-full");
    let mut p = first.pager();
    let id = agent(&mut p);
    std::fs::remove_dir_all(first.dir.join("agents")).unwrap();
    for _ in 0..3 {
        assert!(!is_lost(&mut p, &id));
    }
    let events = replay(&first.dir.join("j.jsonl")).unwrap();
    let said = |e: &&Event| matches!(e, Event::Degraded { reason } if reason.contains("outlive"));
    assert_eq!(events.iter().filter(said).count(), 1);
}

/// Something that `remove_file` refuses, for root too.
fn make_undeletable(file: &Path) {
    std::fs::create_dir(file.with_extension("json.new")).unwrap();
}

/// It would be back after the next start, so it must not seem to be gone.
#[test]
fn an_agent_whose_file_stays_is_not_deleted_and_that_is_said() {
    let first = Start::new("bloomery-restart-undeletable");
    let mut p = first.pager();
    let id = agent(&mut p);
    make_undeletable(&first.file(&id));
    match p.remove_agent(&id, "test") {
        Err(PagerError::NotDeleted { agent, reason }) => {
            assert_eq!(agent, id);
            assert!(reason.contains("could not be removed"), "{reason}");
        }
        other => panic!("{other:?}"),
    }
    let events = replay(&first.dir.join("j.jsonl")).unwrap();
    let said = |e: &Event| matches!(e, Event::Degraded { reason } if reason.contains("is not deleted") && reason.contains(&id));
    assert!(events.iter().any(said), "{events:?}");
    let removed = |e: &Event| matches!(e, Event::AgentRemoved { .. });
    assert!(!events.iter().any(removed));
    // As it was: it works, and the next start has it.
    assert!(!is_lost(&mut p, &id));
    assert_eq!(history(&p), "remember HERON\nwhich word?");

    std::fs::remove_dir(first.file(&id).with_extension("json.new")).unwrap();
    p.remove_agent(&id, "test").unwrap();
    assert_eq!(first.files("agents"), 0);
    let p = first.next().pager();
    assert!(p.status().agents.is_empty());
}

/// A daemon that was killed while it wrote an agent down leaves half a file.
#[test]
fn what_is_left_of_writing_an_agent_goes_with_it() {
    let first = Start::new("bloomery-restart-half");
    let mut p = first.pager();
    let id = agent(&mut p);
    std::fs::write(first.file(&id).with_extension("json.new"), "{").unwrap();
    p.remove_agent(&id, "test").unwrap();
    assert_eq!(first.files("agents"), 0);
}

#[test]
fn an_old_agent_whose_file_stays_is_not_back_and_that_is_said() {
    let first = Start::new("bloomery-restart-old-stays");
    let mut p = first.pager();
    let id = agent(&mut p);
    let second = first.next();
    edit(&second.file(&id), |a| a["last_used"] = 0.into());
    make_undeletable(&second.file(&id));
    let p = second.pager();
    assert!(p.status().agents.is_empty());
    let events = replay(&second.dir.join("j.jsonl")).unwrap();
    let said = |e: &Event| matches!(e, Event::Degraded { reason } if reason.contains(&id) && reason.contains("could not be removed"));
    assert!(events.iter().any(said), "{events:?}");
}
