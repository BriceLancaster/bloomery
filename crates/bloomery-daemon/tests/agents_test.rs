use bloomery_daemon::agents::{model_digest, Image, ImageFetch, ImageStore};

#[test]
fn image_ram_then_spill_then_take() {
    let dir = std::env::temp_dir().join("bloomery-img-test");
    let _ = std::fs::remove_dir_all(&dir);
    let mut st = ImageStore::new(&dir).unwrap();
    st.put_ram("a1", "digestX", vec![1, 2, 3]);
    match st.take("a1", "digestX") {
        ImageFetch::Found(Image::Ram(b)) => assert_eq!(b, vec![1, 2, 3]),
        o => panic!("{o:?}"),
    }
    st.put_ram("a1", "digestX", vec![1, 2, 3]);
    st.spill("a1").unwrap();
    match st.take("a1", "digestX") {
        ImageFetch::Found(Image::Nvme(f)) => {
            assert_eq!(std::fs::read(f.path()).unwrap(), vec![1, 2, 3])
        }
        o => panic!("{o:?}"),
    }
}

#[test]
fn stale_digest_is_invalidation_not_error() {
    let dir = std::env::temp_dir().join("bloomery-img-test2");
    let _ = std::fs::remove_dir_all(&dir);
    let mut st = ImageStore::new(&dir).unwrap();
    st.put_ram("a1", "old", vec![9]);
    assert!(matches!(st.take("a1", "new"), ImageFetch::StaleDigest));
    assert!(matches!(st.take("nobody", "d"), ImageFetch::Missing));
}

#[test]
fn digest_changes_with_content() {
    let dir = std::env::temp_dir().join("bloomery-digest-test");
    std::fs::create_dir_all(&dir).unwrap();
    let (p1, p2) = (dir.join("m1"), dir.join("m2"));
    std::fs::write(&p1, b"AAAA").unwrap();
    std::fs::write(&p2, b"BBBB").unwrap();
    assert_ne!(model_digest(&p1).unwrap(), model_digest(&p2).unwrap());
}

#[test]
fn digest_covers_the_whole_file_not_just_the_prefix() {
    let dir = std::env::temp_dir().join("bloomery-digest-2a");
    std::fs::create_dir_all(&dir).unwrap();
    let (p1, p2) = (dir.join("m1"), dir.join("m2"));
    // Identical 2 MiB prefix, identical length, differing only in the last byte —
    // the Phase 1 digest (first 1 MiB + length) collides on these by construction.
    let a = vec![0xAAu8; 2 * 1024 * 1024 + 1];
    let mut b = a.clone();
    *b.last_mut().unwrap() = 0xBB;
    std::fs::write(&p1, &a).unwrap();
    std::fs::write(&p2, &b).unwrap();
    assert_ne!(model_digest(&p1).unwrap(), model_digest(&p2).unwrap());
}

/// Binding obligation from Task 11's review: an over-long or truncated KV
/// image must never restore as a bogus success. `spill` records the byte
/// length alongside the digest at save time; `take` must verify the bytes it
/// actually reads back off disk match that recorded length before handing
/// them to a caller, and report `Corrupt` (cold-start territory, not a
/// silent short read) when they don't.
#[test]
fn spilled_image_truncated_on_disk_is_corrupt_not_bogus_success() {
    let dir = std::env::temp_dir().join("bloomery-img-test-corrupt");
    let _ = std::fs::remove_dir_all(&dir);
    let mut st = ImageStore::new(&dir).unwrap();
    st.put_ram("a1", "digestX", vec![1, 2, 3, 4, 5]);
    st.spill("a1").unwrap();

    let spilled_path = dir.join("a1.digestX.kvimg");
    assert!(
        spilled_path.exists(),
        "spill must write {{id}}.{{digest}}.kvimg"
    );
    std::fs::write(&spilled_path, vec![1, 2]).unwrap();

    match st.take("a1", "digestX") {
        ImageFetch::Corrupt => {}
        o => panic!("{o:?}"),
    }
}

/// Review finding (Important #1): `spill` used to remove the RAM entry
/// *before* attempting the disk write. If the write failed (ENOSPC, EIO,
/// permissions), the bytes were already gone from RAM and never made it to
/// disk — silently indistinguishable from an id that was never spilled.
/// This replaces the spill dir with a plain file after `ImageStore::new`
/// creates it as a real directory, so any write underneath it fails
/// structurally (`ENOTDIR`) regardless of process privileges — robust even
/// when tests run as root, where a chmod-based permission test would be
/// silently bypassed.
#[test]
fn spill_write_failure_preserves_ram_copy() {
    let dir = std::env::temp_dir().join("bloomery-img-test-spill-fail");
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_file(&dir);
    let mut st = ImageStore::new(&dir).unwrap();
    st.put_ram("a1", "digestX", vec![1, 2, 3]);

    // Swap the spill dir out for a regular file: any write under it now
    // fails at the filesystem level, not via a permission check.
    std::fs::remove_dir_all(&dir).unwrap();
    std::fs::write(&dir, b"not a directory").unwrap();

    let result = st.spill("a1");
    assert!(result.is_err(), "spill should report the write failure");

    match st.take("a1", "digestX") {
        ImageFetch::Found(Image::Ram(b)) => assert_eq!(b, vec![1, 2, 3]),
        o => panic!("spill failure must not lose the only copy: {o:?}"),
    }

    // Leave a clean filesystem behind for other tests / future runs.
    let _ = std::fs::remove_file(&dir);
}

/// Review finding (Important #2): traced resurrection path.
/// `put_ram(id, D1) + spill` -> `put_ram(id, D2)` -> `take(id, D2)` consumes
/// the RAM copy -> a later `take(id, D1)` used to find the untouched D1
/// spill entry (digest and recorded length both still match) and return a
/// clean `Nvme(..)` — resurrecting an image the id's owner has already
/// moved past. `put_ram` must invalidate (drop the index entry for, and
/// best-effort delete the file of) any spilled image for that id, so the
/// old digest is simply gone, not silently servable again.
#[test]
fn put_ram_invalidates_previously_spilled_entry_for_same_id() {
    let dir = std::env::temp_dir().join("bloomery-img-test-resurrection");
    let _ = std::fs::remove_dir_all(&dir);
    let mut st = ImageStore::new(&dir).unwrap();

    st.put_ram("a1", "D1", vec![1, 1, 1]);
    st.spill("a1").unwrap();

    st.put_ram("a1", "D2", vec![2, 2, 2]);
    match st.take("a1", "D2") {
        ImageFetch::Found(Image::Ram(b)) => assert_eq!(b, vec![2, 2, 2]),
        o => panic!("{o:?}"),
    }

    // The D1 image no longer exists as far as the store is concerned —
    // never a clean Nvme hit for a digest the id has moved past.
    match st.take("a1", "D1") {
        ImageFetch::Missing => {}
        o => panic!("stale spilled image resurrected as {o:?}, expected Missing"),
    }
}

/// `drop_image` (Task 15's `Pager::remove_agent` cleanup): removes a RAM
/// image outright, and removes a spilled image's index entry *and* its
/// backing file, so neither tier can resurrect it for a later `take`.
#[test]
fn drop_image_removes_ram_and_spilled_entries_and_the_spill_file() {
    let dir = std::env::temp_dir().join("bloomery-img-test-drop");
    let _ = std::fs::remove_dir_all(&dir);
    let mut st = ImageStore::new(&dir).unwrap();

    st.put_ram("a1", "digestX", vec![1, 2, 3]);
    st.drop_image("a1");
    assert!(matches!(st.take("a1", "digestX"), ImageFetch::Missing));

    st.put_ram("a2", "digestX", vec![4, 5, 6]);
    st.spill("a2").unwrap();
    let spilled_path = dir.join("a2.digestX.kvimg");
    assert!(spilled_path.exists());

    st.drop_image("a2");
    assert!(matches!(st.take("a2", "digestX"), ImageFetch::Missing));
    assert!(
        !spilled_path.exists(),
        "drop_image must delete the spill file, not just forget it"
    );

    // Dropping an id with no image at all is a no-op, not an error.
    st.drop_image("nobody");
}

#[test]
fn agent_table_insert_get_remove_and_residents() {
    use bloomery_core::budget::Budget;
    use bloomery_core::geometry::{BoundBy, Window};
    use bloomery_core::scheduler::Resident;
    use bloomery_daemon::agents::{Agent, AgentState, AgentTable};

    let mut table = AgentTable::new();
    let window = Window {
        tokens: 4096,
        bound_by: BoundBy::TrainingCtx,
        vram_unmeasured: true,
    };
    let agent = Agent {
        id: "a1".to_string(),
        model: "qwen".to_string(),
        priority: 100,
        window,
        budget: Budget::new(200_000),
        kv_bytes: 123_456,
        // Deliberately different from `kv_bytes`: `residents()` must hand the
        // planner the *reserved* figure, and two equal numbers could not tell
        // the two fields apart.
        reserved_bytes: 223_456,
        state: AgentState::Resident { ctx: 7 },
        kv_cache: bloomery_substrate::KvCacheType::F16,
        holds_memory: false,
        memory_lost: false,
        only_tokens: false,
        chat: None,
        kept_chat: false,
        on_task: std::sync::Weak::new(),
        one_call: false,
        last_used: 0,
    };
    table.insert(agent);

    assert!(table.get("a1").is_some());
    assert_eq!(table.get("a1").unwrap().kv_bytes, 123_456);

    table.get_mut("a1").unwrap().priority = 50;
    assert_eq!(table.get("a1").unwrap().priority, 50);

    let residents: Vec<Resident> = table.residents();
    assert_eq!(residents.len(), 1);
    assert_eq!(residents[0].id, "a1");
    assert_eq!(
        residents[0].kv_bytes, 223_456,
        "the planner is fed reserved_bytes, not the bare KV"
    );

    let removed = table.remove("a1");
    assert!(removed.is_some());
    assert!(table.get("a1").is_none());
    assert!(table.residents().is_empty());
}

/// Every file in `dir`, by name.
fn saved_files(dir: &std::path::Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

/// Each suspend and resume used to leave its files behind for good, also
/// after the agent was deleted.
#[test]
fn an_image_taken_back_leaves_no_file() {
    let dir = std::env::temp_dir().join(format!("bloomery-img-taken-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut st = ImageStore::new(&dir).unwrap();
    for digest in ["same", "other"] {
        st.put_ram("a1", "same", vec![1, 2, 3]);
        st.put_tokens("a1", "same", Some(vec![7, 8]));
        st.spill("a1").unwrap();
        assert_eq!(saved_files(&dir), ["a1.same.kvimg"]);

        let tokens = st.take_tokens("a1", digest);
        assert_eq!(tokens.is_some(), digest == "same");
        let image = st.take("a1", digest);
        assert_eq!(
            matches!(image, ImageFetch::Found(Image::Nvme(_))),
            digest == "same"
        );
        // An image from disk is read from its file, which goes when it is done.
        assert_eq!(saved_files(&dir).len(), usize::from(digest == "same"));
        drop(image);
        assert_eq!(saved_files(&dir), [""; 0]);
    }

    // One cut short on disk is as useless, and as large.
    st.put_ram("a1", "same", vec![1, 2, 3]);
    st.spill("a1").unwrap();
    std::fs::write(dir.join("a1.same.kvimg"), [1]).unwrap();
    assert!(matches!(st.take("a1", "same"), ImageFetch::Corrupt));
    assert_eq!(saved_files(&dir), [""; 0]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_start_clears_what_an_earlier_daemon_left_and_never_a_running_ones() {
    let dir = std::env::temp_dir().join(format!("bloomery-img-sweep-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut running = ImageStore::new(&dir).unwrap();
    running.put_ram("a1", "d", vec![1, 2, 3]);
    running.put_tokens("a1", "d", Some(vec![7]));
    running.spill("a1").unwrap();
    std::fs::write(dir.join("notes.txt"), "mine").unwrap();
    // From before images had their tokens in the agent's own file.
    std::fs::write(dir.join("a1.d.toklog"), [7, 0, 0, 0]).unwrap();
    let all = ["a1.d.kvimg", "a1.d.toklog", "notes.txt"];

    // A second daemon started by mistake must not cost the first its agents.
    let second = ImageStore::new(&dir).unwrap();
    assert_eq!(saved_files(&dir), all);
    drop(second);
    assert_eq!(saved_files(&dir), all);

    drop(running);
    let _next = ImageStore::new(&dir).unwrap();
    assert_eq!(saved_files(&dir), ["notes.txt"]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// An image that a substrate wrote itself: whole in the file, given out as
/// the file, kept when it is put back and deleted once it was used.
#[test]
fn a_file_image_lives_as_long_as_it_is_needed() {
    let dir = std::env::temp_dir().join("bloomery-img-test-file");
    let _ = std::fs::remove_dir_all(&dir);
    let mut st = ImageStore::new(&dir).unwrap();

    let path = st.new_file("a1", "digestX");
    std::fs::write(&path, [1, 2, 3]).unwrap();
    st.put_file("a1", "digestX", 3, Some(vec![7]));
    let ImageFetch::Found(image) = st.take("a1", "digestX") else {
        panic!("the image is there");
    };
    assert_eq!((image.len(), image.tier()), (3, "nvme"));
    assert!(path.exists());
    assert!(matches!(st.take("a1", "digestX"), ImageFetch::Missing));

    st.put_back("a1", "digestX", image);
    assert!(path.exists());
    let ImageFetch::Found(image) = st.take("a1", "digestX") else {
        panic!("the image is back");
    };
    drop(image);
    assert!(!path.exists());

    // A shorter file than was written is no image.
    let path = st.new_file("a1", "digestX");
    std::fs::write(&path, [1, 2]).unwrap();
    st.put_file("a1", "digestX", 3, None);
    assert!(matches!(st.take("a1", "digestX"), ImageFetch::Corrupt));
    assert!(!path.exists());
}
