//! Model digests, remembered between starts.
//!
//! A digest covers the whole model file, so taking one reads tens of
//! gigabytes, and a daemon needs one for every model before it can serve.
//! This keeps each digest beside what the file system says about its file:
//! where nothing of that has changed, the file is not read again.
//!
//! The digest says which model an agent's image belongs to, so an old digest
//! for a new file must not happen. Size and modification time alone could
//! miss one, since a copy can keep both. The inode and the change time cannot
//! be set by a program, so any replaced or rewritten file shows.

use std::collections::BTreeMap;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::agents::model_digest;

/// A file changed this recently may change again without its times moving:
/// some file systems count in steps of two seconds. Its digest is not kept.
const SETTLED: Duration = Duration::from_secs(3);

/// What tells one state of a file from another without reading it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
struct Stamp {
    inode: u64,
    bytes: u64,
    /// Seconds and nanoseconds since the epoch.
    modified: (i64, i64),
    changed: (i64, i64),
}

impl Stamp {
    fn of(file: &Path) -> std::io::Result<Stamp> {
        let meta = std::fs::metadata(file)?;
        Ok(Stamp {
            inode: meta.ino(),
            bytes: meta.len(),
            modified: (meta.mtime(), meta.mtime_nsec()),
            changed: (meta.ctime(), meta.ctime_nsec()),
        })
    }

    fn is_settled(&self, now: SystemTime) -> bool {
        let settled = now.checked_sub(SETTLED).unwrap_or(UNIX_EPOCH);
        let settled = settled.duration_since(UNIX_EPOCH).unwrap_or_default();
        let settled = i64::try_from(settled.as_secs()).unwrap_or(i64::MAX);
        self.changed.0 < settled && self.modified.0 < settled
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Known {
    #[serde(flatten)]
    stamp: Stamp,
    sha256: String,
}

/// The digests of model files, by path, in one JSON file.
pub struct DigestCache {
    path: PathBuf,
    known: BTreeMap<PathBuf, Known>,
}

impl DigestCache {
    /// Reads the digests at `path`. A missing or unreadable file only costs
    /// reading the models again.
    pub fn open(path: &Path) -> DigestCache {
        let known = std::fs::read(path)
            .ok()
            .and_then(|text| serde_json::from_slice(&text).ok())
            .unwrap_or_default();
        DigestCache {
            path: path.to_path_buf(),
            known,
        }
    }

    /// [`model_digest`] of `file`, without reading it when it is the file a
    /// digest is known for.
    pub fn digest(&mut self, file: &Path) -> std::io::Result<String> {
        let file = file.canonicalize()?;
        let started = SystemTime::now();
        let before = Stamp::of(&file)?;
        if let Some(known) = self.known.get(&file).filter(|k| k.stamp == before) {
            return Ok(known.sha256.clone());
        }
        let sha256 = model_digest(&file)?;
        let stamp = Stamp::of(&file)?;
        if stamp == before && stamp.is_settled(started) {
            let sha256 = sha256.clone();
            self.known.insert(file, Known { stamp, sha256 });
        } else {
            self.known.remove(&file);
        }
        if let Err(e) = self.write() {
            eprintln!(
                "bloomery-daemon: warning: could not keep model digests in {}: {e}; the next \
                 start reads the models again",
                self.path.display()
            );
        }
        Ok(sha256)
    }

    /// Whole or not at all: a daemon can be killed at any moment.
    fn write(&self) -> std::io::Result<()> {
        let new = self.path.with_extension("new");
        std::fs::write(&new, serde_json::to_vec_pretty(&self.known)?)?;
        std::fs::rename(&new, &self.path)
    }
}
