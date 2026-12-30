use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use bloomery_daemon::agents::model_digest;
use bloomery_daemon::digests::DigestCache;

/// A folder with a model file in it, old enough for its digest to be kept.
/// The change time cannot be set, so the test has to wait for it.
fn settled_models(name: &str, models: &[&str]) -> (PathBuf, Vec<PathBuf>) {
    let dir = std::env::temp_dir().join(format!("bloomery-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let files: Vec<PathBuf> = models.iter().map(|m| dir.join(m)).collect();
    for file in &files {
        std::fs::write(file, b"weights").unwrap();
    }
    std::thread::sleep(Duration::from_millis(4_200));
    (dir, files)
}

/// Writes a wrong digest over every known one: whoever gets it back was
/// answered without the file being read.
fn mark(cache: &Path) {
    let text = std::fs::read_to_string(cache).unwrap();
    let mut known: serde_json::Value = serde_json::from_str(&text).unwrap();
    for entry in known.as_object_mut().unwrap().values_mut() {
        entry["sha256"] = "remembered".into();
    }
    std::fs::write(cache, known.to_string()).unwrap();
}

#[test]
fn an_unchanged_file_is_read_once_and_a_changed_one_again() {
    let (dir, files) = settled_models("digests", &["same", "rewritten", "replaced", "touched"]);
    let cache = dir.join("digests.json");
    let whole = model_digest(&files[0]).unwrap();
    let mut first = DigestCache::open(&cache);
    for file in &files {
        assert_eq!(first.digest(file).unwrap(), whole);
    }
    mark(&cache);

    // The same size and the same modification time as before, both times.
    let modified = std::fs::metadata(&files[1]).unwrap().modified().unwrap();
    std::fs::write(&files[1], b"WEIGHTS").unwrap();
    let copy = dir.join("copy");
    std::fs::write(&copy, b"WEIGHTS").unwrap();
    std::fs::rename(&copy, &files[2]).unwrap();
    for file in &files[1..3] {
        let file = std::fs::File::options().write(true).open(file).unwrap();
        file.set_modified(modified).unwrap();
    }
    let touched = std::fs::File::options()
        .write(true)
        .open(&files[3])
        .unwrap();
    touched.set_modified(SystemTime::now()).unwrap();

    let mut next = DigestCache::open(&cache);
    assert_eq!(next.digest(&files[0]).unwrap(), "remembered");
    let new = model_digest(&files[1]).unwrap();
    assert_ne!(new, whole);
    assert_eq!(next.digest(&files[1]).unwrap(), new);
    assert_eq!(next.digest(&files[2]).unwrap(), new);
    assert_eq!(next.digest(&files[3]).unwrap(), whole);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_file_that_just_changed_is_not_remembered() {
    let dir = std::env::temp_dir().join(format!("bloomery-digests-new-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (cache, file) = (dir.join("digests.json"), dir.join("model"));
    std::fs::write(&file, b"weights").unwrap();
    DigestCache::open(&cache).digest(&file).unwrap();
    assert_eq!(std::fs::read_to_string(&cache).unwrap().trim(), "{}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_damaged_or_missing_record_only_costs_the_reading() {
    let dir = std::env::temp_dir().join(format!("bloomery-digests-bad-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (cache, file) = (dir.join("digests.json"), dir.join("model"));
    std::fs::write(&file, b"weights").unwrap();
    let whole = model_digest(&file).unwrap();
    assert_eq!(DigestCache::open(&cache).digest(&file).unwrap(), whole);
    std::fs::write(&cache, b"{\"half").unwrap();
    assert_eq!(DigestCache::open(&cache).digest(&file).unwrap(), whole);
    // Nowhere to write it: the digest is still the answer.
    let nowhere = dir.join("no-such-folder").join("digests.json");
    assert_eq!(DigestCache::open(&nowhere).digest(&file).unwrap(), whole);
    assert!(DigestCache::open(&cache).digest(&dir.join("gone")).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}
