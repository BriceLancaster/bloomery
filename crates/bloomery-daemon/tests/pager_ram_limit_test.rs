//! How much RAM the images of evicted agents may take, on a substrate that
//! hands its images over in RAM the way llama.cpp does.

mod common;

use std::path::{Path, PathBuf};

use bloomery_core::journal::{replay, Event, PagerOpKind};
use bloomery_daemon::pager::*;
use bloomery_substrate::fake::FakeSubstrate;
use common::pager::{fresh_dir, meta, pager_in, write_gguf};

/// Room on the card for one agent, so each new one evicts the one before.
fn setup(name: &str) -> (Pager<FakeSubstrate>, PathBuf, PathBuf) {
    let dir = fresh_dir(name);
    let (mut pager, journal, images) = pager_in(&dir, 16, Some(300 * 1024 * 1024));
    let gguf = write_gguf(&dir, "fake.gguf", b"weights");
    pager
        .register_model("qwen", &gguf, meta(1000), None)
        .unwrap();
    (pager, journal, images)
}

fn talk(pager: &mut Pager<FakeSubstrate>, priority: u8, prompt: &str) -> String {
    let agent = pager.create_agent("qwen", priority, None, 10_000).unwrap();
    pager.infer(&agent.id, prompt, 16, None).unwrap();
    agent.id
}

/// The saves and moves of the journal: which agent, what, where to.
fn moves(journal: &Path) -> Vec<(String, PagerOpKind, String)> {
    let events = replay(journal).unwrap();
    let rows = events.into_iter().filter_map(|e| match e {
        Event::PagerOp {
            id, op, image_tier, ..
        } => Some((id, op, image_tier)),
        _ => None,
    });
    rows.collect()
}

fn image_len(journal: &Path) -> u64 {
    let events = replay(journal).unwrap();
    let len = events.iter().find_map(|e| match e {
        Event::PagerOp { bytes, .. } => Some(*bytes),
        _ => None,
    });
    len.unwrap()
}

#[test]
fn past_the_limit_the_oldest_image_goes_to_disk() {
    let (mut p, journal, images) = setup("bloomery-ram-limit");
    let a = talk(&mut p, 10, "one word");
    let b = talk(&mut p, 20, "two word"); // evicts a
    let one = image_len(&journal);
    p.set_image_ram_bytes(2 * one);
    let c = talk(&mut p, 30, "six word"); // evicts b: exactly at the limit
    assert_eq!(std::fs::read_dir(&images).unwrap().count(), 0);
    talk(&mut p, 40, "ten word"); // evicts c: a has to go
    let row = |id: &str, op, tier: &str| (id.to_string(), op, tier.to_string());
    assert_eq!(
        moves(&journal),
        [
            row(&a, PagerOpKind::EvictSave, "ram"),
            row(&b, PagerOpKind::EvictSave, "ram"),
            row(&c, PagerOpKind::EvictSave, "ram"),
            row(&a, PagerOpKind::Spill, "nvme"),
        ]
    );

    // Either tier gives its agent back whole.
    p.release_gpu().unwrap();
    for (id, tier) in [(&a, "nvme"), (&b, "ram")] {
        p.resume(id).unwrap();
        let last = moves(&journal).pop().unwrap();
        assert_eq!(last, row(id, PagerOpKind::ResumeLoad, tier));
        p.suspend(id).unwrap();
    }
}

#[test]
fn an_image_larger_than_the_limit_goes_straight_to_disk() {
    let (mut p, journal, images) = setup("bloomery-ram-limit-zero");
    p.set_image_ram_bytes(0);
    let a = talk(&mut p, 10, "hello from a");
    talk(&mut p, 20, "hello from b");
    let row = (a, PagerOpKind::EvictSave, "nvme".to_string());
    assert_eq!(moves(&journal), [row]);
    assert_eq!(std::fs::read_dir(&images).unwrap().count(), 1);
}

#[test]
fn a_disk_that_refuses_loses_nothing_and_is_asked_once() {
    let (mut p, journal, images) = setup("bloomery-ram-limit-disk");
    let a = talk(&mut p, 10, "hello from a");
    let b = talk(&mut p, 20, "hello from b");
    std::fs::remove_dir_all(&images).unwrap();
    p.set_image_ram_bytes(image_len(&journal));
    talk(&mut p, 30, "hello from c"); // evicts b, and a cannot go
    let refused = |e: &Event| match e {
        Event::Degraded { reason } => reason.contains("over their RAM limit"),
        _ => false,
    };
    let count = replay(&journal)
        .unwrap()
        .iter()
        .filter(|e| refused(e))
        .count();
    assert_eq!(count, 1);

    // The next save asks again, and nothing was lost meanwhile.
    std::fs::create_dir_all(&images).unwrap();
    p.release_gpu().unwrap();
    let spilled = (a.clone(), PagerOpKind::Spill, "nvme".to_string());
    assert_eq!(moves(&journal).pop().unwrap(), spilled);
    for id in [&a, &b] {
        p.resume(id).unwrap();
        let (last, op, _) = moves(&journal).pop().unwrap();
        assert_eq!((&last, op), (id, PagerOpKind::ResumeLoad));
        p.suspend(id).unwrap();
    }
}

#[test]
fn agent_ids_of_two_starts_never_meet() {
    let start = std::time::UNIX_EPOCH + std::time::Duration::from_millis(1_798_657_200_000);
    let mut ids = Vec::new();
    for later in [0, 1] {
        let (mut p, _, _) = setup("bloomery-boot-tag");
        p.set_boot_tag(start + std::time::Duration::from_millis(later));
        ids.push(talk(&mut p, 10, "hello"));
        ids.push(talk(&mut p, 20, "hello"));
    }
    assert_eq!(ids[0], "a1-myai21s0");
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), 4);
}
