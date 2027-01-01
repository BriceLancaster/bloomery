//! Finished `/v1` chats that wait for their next turn in a folder on disk
//! instead of in RAM (`kept_chats_dir`).
//!
//! **Why.** A chat of 8,600 tokens on Qwen3 14B takes 1.3 GiB. In RAM it is
//! back the soonest (`pager::reuse`), but a machine may have better use for
//! that room. With a folder set, no waiting chat is in RAM at all: llama.cpp
//! writes and reads the image layer by layer, so there is no whole copy of it
//! on the way either.
//!
//! **Only in that folder.** It is never created here, and nothing goes
//! anywhere else instead. A folder on a drive that is not mounted is missing,
//! so what is meant for a second drive cannot end up on the first. Nor does
//! another file system that turns up in its place get any. While the folder
//! cannot be used, chats are dropped and read again, and the journal says why.
//!
//! **Only if it helps.** Reading a chat again takes no disk at all. Where the
//! speeds measured here say that saving and loading would take longer, which
//! is likely for a small model or a slow disk, the chat is dropped instead. An
//! old measurement does not count, so the disk gets another try.
//!
//! **Written as little as possible.** Each turn adds to a chat, and the image
//! is one piece. But what it holds stays right while the chat grows, so the
//! file is kept while its chat is on the card. If the chat has grown little
//! when it leaves again, nothing is written: its next turn loads the old image
//! and reads the rest.
//!
//! **Cleaning up.** The chats take `kept_chats_disk_mib` at most and leave
//! [`FREE_RESERVE`] of the disk free; the oldest go first. A chat that is
//! dropped takes its file along. What a killed daemon left is removed by the
//! next one, which can tell it by its name.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use bloomery_core::journal::PagerOpKind;
use bloomery_substrate::{CtxHandle, Substrate};

use super::journal as jrnl;
use super::{substrate_msg, Pager, PagerError};

/// What the chats leave free for everything else on that disk.
pub const FREE_RESERVE: u64 = 10 * 1024 * 1024 * 1024;

/// Nothing else has this ending, so the files of an earlier daemon can be
/// told from whatever else is in the folder.
const ENDING: &str = "kvchat";

/// How long a measurement counts, and how long a disk that failed is left
/// alone.
const TEN_MINUTES_MS: u64 = 10 * 60 * 1000;

/// An image serves again without being written while the chat has grown by
/// less than this part of it. Reading that much takes about as long as it
/// takes to save the whole.
const GROWTH: usize = 8;

pub(super) struct ChatDisk {
    dir: PathBuf,
    limit: u64,
    reserve: u64,
    /// The file system the folder was on when it was first found, and the
    /// lock that keeps another daemon out.
    open: Option<(u64, File)>,
    /// The journal knows that it cannot be used.
    has_said: bool,
    paused_until: u64,
    speeds: Speeds,
}

impl ChatDisk {
    /// Whether the folder is there and ours, looked up anew: a drive can go
    /// at any time.
    fn check(&mut self, now: u64) -> Result<(), String> {
        if now < self.paused_until {
            return Err("writing there failed a moment ago".to_string());
        }
        let found = std::fs::metadata(&self.dir).map_err(|e| e.to_string())?;
        if !found.is_dir() {
            return Err("it is not a folder".to_string());
        }
        match &self.open {
            Some((dev, _)) if *dev == found.dev() => Ok(()),
            Some(_) => Err("another drive is there than before".to_string()),
            None => {
                let lock = File::open(&self.dir).map_err(|e| e.to_string())?;
                lock.try_lock()
                    .map_err(|_| "another daemon uses it".to_string())?;
                self.open = Some((found.dev(), lock));
                self.sweep();
                Ok(())
            }
        }
    }

    /// Removes what an earlier daemon left. No chat of this one is here yet.
    fn sweep(&self) {
        let entries = std::fs::read_dir(&self.dir).into_iter().flatten().flatten();
        for path in entries.map(|entry| entry.path()) {
            if path.extension().is_some_and(|ext| ext == ENDING) {
                let _ = std::fs::remove_file(path);
            }
        }
    }

    /// An empty file for `id`'s image that only this user can read.
    fn new_file(&self, id: &str) -> std::io::Result<PathBuf> {
        let path = self.dir.join(format!("{id}.{ENDING}"));
        let _ = std::fs::remove_file(&path);
        let mut new = OpenOptions::new();
        new.write(true).create_new(true).mode(0o600).open(&path)?;
        Ok(path)
    }
}

/// How fast things went, each with the time it was measured.
#[derive(Debug, Default)]
struct Speeds {
    /// Bytes a millisecond.
    save: Option<(f64, u64)>,
    load: Option<(f64, u64)>,
    /// Tokens a millisecond, by model.
    read: HashMap<String, (f64, u64)>,
}

/// `amount` a millisecond, unless it is too little to tell.
fn speed(amount: u64, least: u64, took_ms: u64, now: u64) -> Option<(f64, u64)> {
    (amount >= least && took_ms >= 5).then(|| (amount as f64 / took_ms as f64, now))
}

impl Speeds {
    const LEAST_BYTES: u64 = 16 * 1024 * 1024;
    const LEAST_TOKENS: u64 = 256;

    /// Whether `tokens` of `model` are back sooner from an image of `bytes`
    /// than by reading them, with the time it takes to save it if it still
    /// `has_to_be_saved`. Yes, as long as nobody can tell.
    fn disk_is_faster(
        &self,
        model: &str,
        tokens: usize,
        bytes: u64,
        has_to_be_saved: bool,
        now: u64,
    ) -> bool {
        let fresh =
            |(speed, at): (f64, u64)| (now.saturating_sub(at) < TEN_MINUTES_MS).then_some(speed);
        let of = |measured: Option<(f64, u64)>| measured.and_then(fresh);
        let Some(read) = of(self.read.get(model).copied()) else {
            return true;
        };
        // One of the two alone can already be too slow.
        let load = of(self.load).map_or(0.0, |s| bytes as f64 / s);
        let save = of(self.save)
            .filter(|_| has_to_be_saved)
            .map_or(0.0, |s| bytes as f64 / s);
        load + save <= tokens as f64 / read
    }
}

impl<S: Substrate> Pager<S> {
    /// Has finished chats wait in `dir` instead of in RAM, with `limit` bytes
    /// in all, as long as `reserve` bytes of the disk stay free. Returns what
    /// is wrong with the folder, if it cannot be used now.
    pub fn set_chat_disk(
        &mut self,
        dir: &Path,
        limit: u64,
        reserve: u64,
    ) -> Result<Option<String>, PagerError> {
        self.chat_disk = Some(ChatDisk {
            dir: dir.to_path_buf(),
            limit,
            reserve,
            open: None,
            has_said: false,
            paused_until: 0,
            speeds: Speeds::default(),
        });
        self.chat_disk_trouble()
    }

    /// What keeps chats off the disk now. The journal hears it once for a
    /// stretch of trouble.
    fn chat_disk_trouble(&mut self) -> Result<Option<String>, PagerError> {
        let now = (self.clock)();
        let Some(disk) = &mut self.chat_disk else {
            return Ok(None);
        };
        let trouble = disk.check(now).err();
        let trouble = trouble.map(|why| {
            format!(
                "finished chats are read again instead of waiting in {}: {why}",
                disk.dir.display()
            )
        });
        let had_said = std::mem::replace(&mut disk.has_said, trouble.is_some());
        if let Some(what) = trouble.as_ref().filter(|_| !had_said) {
            jrnl::degraded(&mut self.journal, what.clone())?;
        }
        Ok(trouble)
    }

    /// Saves kept chat `id`, which holds `tokens` in context `ctx`, to the
    /// folder. `false`, and nothing done to the chat, where that cannot be or
    /// is of no use.
    pub(super) fn save_chat_to_disk(
        &mut self,
        id: &str,
        ctx: CtxHandle,
        model: &str,
        digest: &str,
        tokens: Vec<i32>,
        about: u64,
    ) -> Result<bool, PagerError> {
        if self.chat_disk_trouble()?.is_some() {
            return Ok(false);
        }
        let now = (self.clock)();
        let Some(disk) = &self.chat_disk else {
            return Ok(false);
        };
        // The image it came from still serves, if the chat grew little.
        let count = tokens.len();
        let same = |held: &[i32]| held.iter().zip(&tokens).take_while(|(a, b)| a == b).count();
        let serves = self.images.behind(id).map_or(0, same);
        if serves > 0 && count - serves <= serves / GROWTH {
            let is_faster = disk.speeds.disk_is_faster(model, serves, about, false, now);
            if is_faster && self.images.behind_to_front(id) {
                let op = PagerOpKind::EvictSave;
                let no_time = std::time::Duration::ZERO;
                jrnl::pager_op(&mut self.journal, id, op, 0, no_time, "chat-disk")?;
                return Ok(true);
            }
        }
        if !disk.speeds.disk_is_faster(model, count, about, true, now) {
            return Ok(false);
        }
        self.images.drop_image(id);
        if !self.make_room_on_chat_disk(about)? {
            return Ok(false);
        }
        let started = std::time::Instant::now();
        let written = self.write_chat(id, ctx);
        let took = started.elapsed();
        let Some(disk) = &mut self.chat_disk else {
            return Ok(false);
        };
        let (path, len) = match written {
            Ok(written) => written,
            Err(why) => {
                disk.paused_until = now.saturating_add(TEN_MINUTES_MS);
                disk.has_said = true;
                let dir = disk.dir.display();
                let what = format!("a finished chat could not be saved in {dir}: {why}");
                jrnl::degraded(&mut self.journal, what)?;
                return Ok(false);
            }
        };
        let took_ms = u64::try_from(took.as_millis()).unwrap_or(u64::MAX);
        let saved = speed(len, Speeds::LEAST_BYTES, took_ms, now);
        disk.speeds.save = saved.or(disk.speeds.save);
        self.images.put_file_at(id, digest, path, len, tokens);
        let op = PagerOpKind::EvictSave;
        jrnl::pager_op(&mut self.journal, id, op, len, took, "chat-disk")?;
        Ok(true)
    }

    /// Writes what `ctx` holds to a new file, and leaves none if it fails.
    fn write_chat(&mut self, id: &str, ctx: CtxHandle) -> Result<(PathBuf, u64), String> {
        let disk = self.chat_disk.as_ref().ok_or("no folder is set")?;
        let path = disk.new_file(id).map_err(|e| e.to_string())?;
        let written = match self.substrate.stream_state_to(ctx, &path) {
            Ok(Some(len)) => Ok(len),
            Ok(None) => self
                .substrate
                .save_state(ctx)
                .map_err(|e| substrate_msg(&e))
                .and_then(|image| {
                    std::fs::write(&path, &image).map_err(|e| e.to_string())?;
                    Ok(image.len() as u64)
                }),
            Err(e) => Err(substrate_msg(&e)),
        };
        match written {
            Ok(len) => Ok((path, len)),
            Err(why) => {
                let _ = std::fs::remove_file(path);
                Err(why)
            }
        }
    }

    /// Drops the oldest chats on the disk until `bytes` more fit its limit
    /// and the free space. Returns whether they do.
    fn make_room_on_chat_disk(&mut self, bytes: u64) -> Result<bool, PagerError> {
        loop {
            let Some(disk) = &self.chat_disk else {
                return Ok(false);
            };
            let chats = self.table.iter().filter(|a| a.one_call);
            let used: u64 = chats.map(|a| self.images.len_in_files(&a.id)).sum();
            let has_room = used.saturating_add(bytes) <= disk.limit
                && free_bytes(&disk.dir)
                    .is_none_or(|free| free >= bytes.saturating_add(disk.reserve));
            if has_room {
                return Ok(true);
            }
            // Not one after the other for a chat that would never fit.
            if bytes > disk.limit || !self.drop_oldest_waiting_chat("the disk for chats is full")? {
                return Ok(false);
            }
        }
    }

    /// Notes how long it took to load a chat's image of `bytes`.
    pub(super) fn chat_was_loaded(&mut self, bytes: u64, took_ms: u64) {
        let now = (self.clock)();
        if let Some(disk) = &mut self.chat_disk {
            let loaded = speed(bytes, Speeds::LEAST_BYTES, took_ms, now);
            disk.speeds.load = loaded.or(disk.speeds.load);
        }
    }

    /// Notes how long `model` took to read `tokens` of a prompt.
    pub(super) fn prompt_was_read(&mut self, model: &str, tokens: u32, took_ms: u64) {
        let now = (self.clock)();
        if let Some(disk) = &mut self.chat_disk {
            if let Some(read) = speed(u64::from(tokens), Speeds::LEAST_TOKENS, took_ms, now) {
                disk.speeds.read.insert(model.to_string(), read);
            }
        }
    }
}

/// What this user could still write to the disk that `dir` is on.
fn free_bytes(dir: &Path) -> Option<u64> {
    let path = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
    let mut found = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: `path` ends in a zero byte, `found` is valid to write to, and
    // it is only read after a 0, which says that it was filled in.
    let found = unsafe {
        if libc::statvfs(path.as_ptr(), found.as_mut_ptr()) != 0 {
            return None;
        }
        found.assume_init()
    };
    Some(found.f_bavail.saturating_mul(found.f_frsize))
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;

    /// The numbers of Qwen3 14B and a chat of 8,600 tokens on the 5080.
    #[test]
    fn a_chat_goes_to_the_disk_only_if_it_is_back_sooner_from_there() {
        let mut speeds = Speeds::default();
        let faster = |s: &Speeds, saves, now| s.disk_is_faster("m", 8_600, 4 * GIB / 3, saves, now);
        assert!(faster(&speeds, true, 0), "nobody can tell yet");
        speeds.read.insert("m".to_string(), (8_600.0 / 2_500.0, 0));
        assert!(faster(&speeds, true, 0));

        // 2 GiB a second each way: 1.3 s in all, against 2.5.
        let fast = Some((2.0 * GIB as f64 / 1000.0, 0));
        (speeds.save, speeds.load) = (fast, fast);
        assert!(faster(&speeds, true, 0));

        // 0.5 GiB a second: 2.7 s each way, and 0.8: 1.7 s.
        let slow = |gib: f64| Some((gib * GIB as f64 / 1000.0, 0));
        (speeds.save, speeds.load) = (slow(0.8), slow(0.8));
        assert!(!faster(&speeds, true, 0));
        assert!(faster(&speeds, false, 0), "the image is there already");
        speeds.load = slow(0.5);
        assert!(!faster(&speeds, false, 0));
        assert!(faster(&speeds, true, TEN_MINUTES_MS), "time to try again");
        assert!(speeds.disk_is_faster("other", 8_600, GIB, true, 0));
    }

    #[test]
    fn little_or_quick_work_measures_nothing() {
        assert_eq!(speed(100, 256, 50, 7), None);
        assert_eq!(speed(1000, 256, 4, 7), None);
        assert_eq!(speed(1000, 256, 10, 7), Some((100.0, 7)));
    }
}
