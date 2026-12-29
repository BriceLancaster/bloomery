//! Agents whose images the substrate writes to files itself, the way Basalt
//! does: an image is never in the daemon's RAM, and a save or a load that is
//! refused loses nothing.

mod common;

use std::path::{Path, PathBuf};

use bloomery_core::journal::{replay, Event};
use bloomery_daemon::pager::*;
use bloomery_substrate::{fake::FakeSubstrate, STATE_SIZE_MISMATCH};
use common::pager::{fresh_dir, meta, pager_in, write_gguf};

const MIB: u64 = 1024 * 1024;
const MEMORY: &str = "remember the number 42";

struct Setup {
    pager: Pager<FakeSubstrate>,
    journal: PathBuf,
    images: PathBuf,
    id: String,
}

/// One resident agent that was told [`MEMORY`].
fn setup(name: &str) -> Setup {
    let dir = fresh_dir(name);
    let (mut pager, journal, images) = pager_in(&dir, 4, Some(4096 * MIB));
    pager.substrate_mut().save_images_to_files();
    let gguf = write_gguf(&dir, "qwen.gguf", b"weights");
    pager
        .register_model("qwen", &gguf, meta(100 * MIB), None)
        .unwrap();
    let id = pager
        .create_agent("qwen", 100, Some(1024), 10_000)
        .unwrap()
        .id;
    pager.infer(&id, MEMORY, 8, None).unwrap();
    Setup {
        pager,
        journal,
        images,
        id,
    }
}

fn files(dir: &Path) -> Vec<Vec<u8>> {
    std::fs::read_dir(dir)
        .unwrap()
        .map(|e| std::fs::read(e.unwrap().path()).unwrap())
        .collect()
}

fn tiers(journal: &Path) -> Vec<String> {
    replay(journal)
        .unwrap()
        .into_iter()
        .filter_map(|e| match e {
            Event::PagerOp { image_tier, .. } => Some(image_tier),
            _ => None,
        })
        .collect()
}

fn history(p: &Pager<FakeSubstrate>) -> &str {
    let ctx = p
        .substrate()
        .calls()
        .iter()
        .rev()
        .find_map(|c| c.strip_prefix("create_context:c"))
        .unwrap();
    p.substrate().ctx_history(ctx.parse().unwrap()).unwrap()
}

#[test]
fn a_suspended_agent_is_one_file_until_it_is_back() {
    let mut s = setup("bloomery-imgfile-round-trip");
    s.pager.suspend(&s.id).unwrap();
    assert_eq!(files(&s.images), [MEMORY.as_bytes()]);
    s.pager.resume(&s.id).unwrap();
    assert_eq!(history(&s.pager), MEMORY);
    assert!(files(&s.images).is_empty());
    assert_eq!(tiers(&s.journal), ["nvme", "nvme"]);
}

/// Basalt refuses an image when its RAM is short. The next try finds the
/// same file, and the daemon holds no copy in between.
#[test]
fn a_refused_load_leaves_the_file_for_the_next_try() {
    let mut s = setup("bloomery-imgfile-refused-load");
    s.pager.suspend(&s.id).unwrap();
    for _ in 0..2 {
        s.pager
            .substrate_mut()
            .fail_next_load_state("HTTP 507: RAM is short for the session image");
        assert!(s.pager.resume(&s.id).is_err());
        assert_eq!(files(&s.images), [MEMORY.as_bytes()]);
    }
    s.pager.resume(&s.id).unwrap();
    assert_eq!(history(&s.pager), MEMORY);
    assert!(files(&s.images).is_empty());
}

#[test]
fn a_refused_save_leaves_the_agent_live() {
    let mut s = setup("bloomery-imgfile-refused-save");
    s.pager
        .substrate_mut()
        .fail_next_save_state("HTTP 507: the disk is short for the session image");
    let refused = format!("{:?}", s.pager.suspend(&s.id).unwrap_err());
    assert!(refused.contains("the disk is short"), "{refused}");
    assert!(files(&s.images).is_empty());
    assert_eq!(history(&s.pager), MEMORY);
    s.pager.infer(&s.id, " and 43", 8, None).unwrap();
    s.pager.suspend(&s.id).unwrap();
    assert_eq!(files(&s.images).len(), 1);
}

#[test]
fn an_image_that_no_longer_fits_is_deleted() {
    let mut s = setup("bloomery-imgfile-mismatch");
    s.pager.suspend(&s.id).unwrap();
    s.pager
        .substrate_mut()
        .fail_next_load_state(&format!("state {STATE_SIZE_MISMATCH}: n_ctx"));
    s.pager.resume(&s.id).unwrap();
    assert!(files(&s.images).is_empty());
    assert_eq!(history(&s.pager), "");
}

#[test]
fn a_removed_agent_takes_its_file_along() {
    let mut s = setup("bloomery-imgfile-removed");
    s.pager.suspend(&s.id).unwrap();
    s.pager.remove_agent(&s.id, "test").unwrap();
    assert!(files(&s.images).is_empty());
}
