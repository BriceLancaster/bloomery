//! Per-agent state: the resident/suspended/fresh table and the KV image
//! store that backs suspend/resume across it.
//!
//! `ImageStore` holds a RAM tier (fast, volatile) and an NVMe spill tier
//! (slower, survives a `spill`). Every image is tagged with the digest of
//! the model it belongs to: [`ImageStore::take`] treats a digest mismatch
//! as *invalidation*, not an error (the model on disk changed since the
//! image was saved, so the image is simply stale), which is why
//! [`ImageFetch::StaleDigest`] is a distinct, non-error variant from
//! [`ImageFetch::Missing`].
//!
//! A substrate that writes its images to a file itself
//! (`Substrate::save_state_to`) skips the RAM tier: the file goes straight
//! into the spill tier and is read from there, so an agent of any length
//! takes no RAM while it is paged out.
//!
//! Every spilled image also records its exact byte length at spill time.
//! `take` re-checks that length against what it actually reads off disk
//! before handing the bytes to a caller: a substrate's `set_data_ext` call
//! returns a bare `bool`, so an over-long or truncated KV image can restore
//! as a *bogus success* at that layer. This is the one place upstream of
//! the substrate that can catch that kind of corruption, so a length
//! mismatch is reported as [`ImageFetch::Corrupt`] rather than silently
//! handed off.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use bloomery_core::journal::AgentId;

/// One agent's paging state.
pub struct Agent {
    pub id: AgentId,
    pub model: String,
    pub priority: u8,
    pub window: bloomery_core::geometry::Window,
    pub budget: bloomery_core::budget::Budget,
    /// `window.tokens * kv_per_token` for this agent's model — the KV cache
    /// alone. **Not** what residency plans against; see [`Agent::reserved_bytes`].
    pub kv_bytes: u64,
    /// What making this agent resident actually costs the VRAM budget:
    /// `kv_bytes` plus the per-context runtime overhead
    /// (`Pager::set_ctx_overhead_bytes`) plus this model's per-context
    /// recurrent-state charge (`GgufMeta::recurrent_state_bytes`, turn-5
    /// spec §2 — 0 for a dense model).
    ///
    /// The terms are different numbers because llama.cpp allocates more than
    /// a KV cache per context: the 2026-08-14 natural-pressure run measured a
    /// 304 MiB `Vulkan0` compute buffer and a 30 MiB host buffer alongside
    /// every 896 MiB KV cache, and planning against the KV alone put six
    /// contexts where five fit and OOM'd the device. A hybrid Gated-DeltaNet
    /// model additionally allocates a fixed recurrent-state buffer per
    /// context that the KV-cache math never counts at all. Every residency
    /// decision — placement, eviction sufficiency, the time-sharing
    /// tiebreak — reads this field, never `kv_bytes`.
    pub reserved_bytes: u64,
    /// What this agent's KV cache is stored as. Fixed at creation: the
    /// window and `kv_bytes` were computed at this element size, and a saved
    /// image only restores into a cache of the same type.
    pub kv_cache: bloomery_substrate::KvCacheType,
    pub state: AgentState,
    /// Whether this agent's context or saved image holds a conversation: set
    /// by its first completed inference. What it decides is whether a
    /// context that vanished took anything with it (`pager::memory_loss`).
    pub holds_memory: bool,
    /// A conversation was lost and the agent has not been told yet. Its next
    /// request is refused once (`pager::memory_loss`).
    pub memory_lost: bool,
    /// Its conversation is only in its token log ([`ImageStore::put_tokens`]),
    /// because its context vanished or could not be saved. Should the log fail
    /// it too, that is a loss, not the cold start of a bad image.
    pub only_tokens: bool,
    /// The `/v1` chat at the end of its conversation (`pager::reuse`).
    pub chat: Option<ChatSpot>,
    /// Made for a `/v1` chat that is over, and kept for the next turn of it
    /// while nothing else needs the room (`pager::reuse`). Nobody else may
    /// use it.
    pub kept_chat: bool,
    /// The task that is using it, for as long as that task keeps its id
    /// alive (`Pager::put_on_task`).
    pub on_task: std::sync::Weak<String>,
    /// Made for one `/v1` request, so it does not outlive the daemon
    /// (`pager::persist`).
    pub one_call: bool,
    /// When somebody last asked for something of it, in seconds since the
    /// epoch (`pager::roster`). Being paged out for another agent, or saved
    /// by a daemon that stops, is no use.
    pub last_used: u64,
}

/// Where in an agent's tokens a chat begins, and with which message: how a
/// request that sends the whole chat again is told from one that adds to it.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ChatSpot {
    pub from: usize,
    pub first_role: String,
    pub first_content: String,
}

/// Where an agent's context currently lives.
pub enum AgentState {
    /// Loaded into the substrate, ready to infer.
    Resident { ctx: bloomery_substrate::CtxHandle },
    /// Evicted; its KV image (if any) lives in the [`ImageStore`].
    Suspended,
    /// Never inferred yet, or its context was lost: nothing to page in or out.
    Fresh,
}

/// The live set of known agents, keyed by [`AgentId`].
#[derive(Default)]
pub struct AgentTable {
    agents: HashMap<AgentId, Agent>,
}

impl AgentTable {
    pub fn new() -> Self {
        Self {
            agents: HashMap::new(),
        }
    }

    pub fn insert(&mut self, agent: Agent) {
        self.agents.insert(agent.id.clone(), agent);
    }

    pub fn get(&self, id: &str) -> Option<&Agent> {
        self.agents.get(id)
    }

    pub fn get_mut(&mut self, id: &str) -> Option<&mut Agent> {
        self.agents.get_mut(id)
    }

    pub fn remove(&mut self, id: &str) -> Option<Agent> {
        self.agents.remove(id)
    }

    /// Every known agent, in unspecified order (the pager sorts where order
    /// is user-visible).
    pub fn iter(&self) -> impl Iterator<Item = &Agent> {
        self.agents.values()
    }

    /// Every currently-resident agent, in the shape the scheduler's
    /// residency planner (`bloomery_core::scheduler::plan_residency`)
    /// consumes. `busy` is always `false`: the pager's lock is held for a
    /// whole reply, so no agent is mid-reply while another is being placed.
    ///
    /// The planner's `kv_bytes` field is fed [`Agent::reserved_bytes`], not
    /// [`Agent::kv_bytes`]. The planner is untouched by that: its field means
    /// "bytes this residency holds, and therefore bytes freed by evicting
    /// it", and the per-context runtime overhead satisfies both halves —
    /// llama.cpp frees the compute buffer with the context.
    pub fn residents(&self) -> Vec<bloomery_core::scheduler::Resident> {
        self.agents
            .values()
            .filter_map(|a| match &a.state {
                AgentState::Resident { .. } => Some(bloomery_core::scheduler::Resident {
                    id: a.id.clone(),
                    priority: a.priority,
                    kv_bytes: a.reserved_bytes,
                    busy: false,
                }),
                _ => None,
            })
            .collect()
    }
}

/// A RAM-resident image: raw bytes tagged with the digest of the model they
/// were saved from.
struct RamEntry {
    digest: String,
    bytes: Vec<u8>,
    /// Counts up with every image stored, so the lowest is the oldest.
    age: u64,
}

/// An image in the NVMe tier, and the byte length it was written with — the
/// ground truth `take` checks the file against before trusting it. The file
/// is deleted with this value: each is gigabytes at a large window, and
/// nothing else refers to it.
#[derive(Debug)]
pub struct ImageFile {
    path: PathBuf,
    len: u64,
}

impl ImageFile {
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ImageFile {
    fn drop(&mut self) {
        match std::fs::remove_file(&self.path) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => eprintln!(
                "bloomery-daemon: warning: the image {} could not be deleted: {e}; the next \
                 start tries again",
                self.path.display()
            ),
            _ => {}
        }
    }
}

/// An NVMe-spilled image and the model digest it was saved under.
struct SpillEntry {
    digest: String,
    file: ImageFile,
}

/// An image that was loaded and may serve again, with the tokens it holds.
struct Behind {
    entry: SpillEntry,
    tokens: Vec<i32>,
}

/// An image on its way from the store into a context.
#[derive(Debug)]
pub enum Image {
    Ram(Vec<u8>),
    Nvme(ImageFile),
}

impl Image {
    pub fn len(&self) -> u64 {
        match self {
            Image::Ram(bytes) => bytes.len() as u64,
            Image::Nvme(file) => file.len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The tier's name in the journal.
    pub fn tier(&self) -> &'static str {
        match self {
            Image::Ram(_) => "ram",
            Image::Nvme(_) => "nvme",
        }
    }
}

/// The tokens a KV image holds, kept beside it (see [`ImageStore::put_tokens`]).
struct TokenLog {
    digest: String,
    tokens: Vec<i32>,
}

/// RAM tier + NVMe spill tier for agent KV images.
pub struct ImageStore {
    ram: HashMap<String, RamEntry>,
    /// Bytes the RAM tier may hold; see [`ImageStore::set_ram_limit`].
    ram_limit: u64,
    next_age: u64,
    spilled: HashMap<String, SpillEntry>,
    /// One token log per image, under the same digest rule: a log saved
    /// under another model's weights is a different tokenizer's tokens.
    token_logs: HashMap<String, TokenLog>,
    /// Images of chats that are on the card again and still hold their
    /// beginning; see [`ImageStore::keep_behind`].
    behind: HashMap<String, Behind>,
    spill_dir: PathBuf,
    /// A lock on `spill_dir`, held while this store is open, so that another
    /// daemon started on it leaves its files alone. `None` when that other
    /// one has it.
    _lock: Option<std::fs::File>,
}

/// The result of [`ImageStore::take`].
#[derive(Debug)]
pub enum ImageFetch {
    /// Found in the tier the image says, whole. An image from the NVMe tier
    /// is still in its file.
    Found(Image),
    /// An image exists for this id, but under a different model digest —
    /// invalidation, not an error. The stale entry is dropped.
    StaleDigest,
    /// No image at all for this id.
    Missing,
    /// An NVMe image was found under the expected digest, but its file
    /// doesn't have the length recorded at spill time.
    Corrupt,
}

impl ImageStore {
    /// [`ImageStore::open`] for a daemon whose agents end with it: what an
    /// earlier one left is cleared, because nothing can ask for it again.
    pub fn new(spill_dir: &Path) -> std::io::Result<ImageStore> {
        let store = Self::open(spill_dir)?;
        store.sweep_unowned();
        Ok(store)
    }

    /// Opens (creating if necessary) `spill_dir` as the NVMe tier. The files
    /// an earlier daemon left stay until [`ImageStore::sweep_unowned`], so
    /// that [`ImageStore::adopt`] can take those of agents that are back.
    /// The folder and what is in it are closed to other users.
    pub fn open(spill_dir: &Path) -> std::io::Result<ImageStore> {
        crate::private::folder(spill_dir)?;
        let lock = std::fs::File::open(spill_dir)?;
        let lock = lock.try_lock().is_ok().then_some(lock);
        Ok(ImageStore {
            ram: HashMap::new(),
            ram_limit: u64::MAX,
            next_age: 0,
            spilled: HashMap::new(),
            token_logs: HashMap::new(),
            behind: HashMap::new(),
            spill_dir: spill_dir.to_path_buf(),
            _lock: lock,
        })
    }

    /// Whether no other daemon had `spill_dir` open first.
    pub fn is_ours(&self) -> bool {
        self._lock.is_some()
    }

    /// Takes `id`'s image from an earlier daemon back in, if its file is
    /// there with the length it was saved with.
    pub fn adopt(&mut self, id: &str, digest: &str, len: u64) -> bool {
        let path = self.spill_dir.join(format!("{id}.{digest}.kvimg"));
        let is_whole = std::fs::metadata(&path).is_ok_and(|on_disk| on_disk.len() == len);
        if is_whole {
            self.put_back(id, digest, Image::Nvme(ImageFile { path, len }));
        }
        is_whole
    }

    /// Best-effort removes the images on disk that belong to no agent here,
    /// and nothing else. Another daemon's stay.
    pub fn sweep_unowned(&self) {
        if !self.is_ours() {
            return;
        }
        let Ok(entries) = std::fs::read_dir(&self.spill_dir) else {
            return;
        };
        let owned = |path: &Path| self.spilled.values().any(|e| e.file.path == path);
        for path in entries.flatten().map(|entry| entry.path()) {
            // `toklog` is what older daemons wrote beside an image.
            let ours = path
                .extension()
                .is_some_and(|ext| ext == "kvimg" || ext == "toklog");
            if ours && !owned(&path) {
                let _ = std::fs::remove_file(path);
            }
        }
    }

    /// The length of `id`'s image on disk, if it has one there.
    pub fn len_on_disk(&self, id: &str) -> Option<u64> {
        self.spilled.get(id).map(|e| e.file.len)
    }

    /// The agents whose image is in RAM.
    pub fn in_ram(&self) -> Vec<String> {
        self.ram.keys().cloned().collect()
    }

    /// Bounds the RAM tier. The store does not move images by itself, since
    /// every move is journaled: whoever adds one asks
    /// [`ImageStore::fits_ram`] first and [`ImageStore::oldest_over_limit`]
    /// after. A new store has no limit.
    pub fn set_ram_limit(&mut self, bytes: u64) {
        self.ram_limit = bytes;
    }

    /// How large `id`'s image in RAM is, 0 without one.
    pub fn len_in_ram(&self, id: &str) -> u64 {
        self.ram.get(id).map_or(0, |e| e.bytes.len() as u64)
    }

    /// What the RAM tier could still take.
    pub fn ram_left(&self) -> u64 {
        let held = self.ram.values().map(|e| e.bytes.len() as u64).sum::<u64>();
        self.ram_limit.saturating_sub(held)
    }

    /// Whether an image of `len` bytes may stay in RAM, once the older ones
    /// have made room for it.
    pub fn fits_ram(&self, len: u64) -> bool {
        len <= self.ram_limit
    }

    /// The agent whose image has been in RAM the longest, while the RAM tier
    /// holds more than its limit.
    pub fn oldest_over_limit(&self) -> Option<String> {
        let held = self.ram.values().map(|e| e.bytes.len() as u64).sum::<u64>();
        let oldest = self.ram.iter().min_by_key(|(_, e)| e.age);
        oldest
            .filter(|_| held > self.ram_limit)
            .map(|(id, _)| id.clone())
    }

    /// Stores (or, with `None`, clears) `id`'s token log: the tokens its
    /// image holds, so a lost or rejected image can be rebuilt by
    /// re-prefilling them instead of starting cold.
    ///
    /// Called right after every image save with whatever the substrate
    /// reported. `None` must clear: a log left over from an earlier save
    /// would describe a different conversation than the newest image.
    pub fn put_tokens(&mut self, id: &str, digest: &str, tokens: Option<Vec<i32>>) {
        self.token_logs.remove(id);
        if let Some(tokens) = tokens {
            self.token_logs.insert(
                id.to_string(),
                TokenLog {
                    digest: digest.to_string(),
                    tokens,
                },
            );
        }
    }

    /// Takes `id`'s token log if it was saved under `expect_digest`. A log
    /// under another digest is dropped, like a stale image.
    pub fn take_tokens(&mut self, id: &str, expect_digest: &str) -> Option<Vec<i32>> {
        let log = self.token_logs.remove(id)?;
        (log.digest == expect_digest).then_some(log.tokens)
    }

    /// `id`'s token log, which stays where it is.
    pub fn tokens(&self, id: &str) -> Option<&[i32]> {
        self.token_logs.get(id).map(|log| log.tokens.as_slice())
    }

    /// Stores (or overwrites) `id`'s image in the RAM tier.
    ///
    /// Also invalidates any NVMe-spilled entry for `id`, best-effort
    /// deleting its backing file (errors, including the file already being
    /// gone, are ignored — this is cleanup, not the source of truth).
    /// Without this, a fresh RAM image followed by a spill under a new
    /// digest leaves the *old* spilled entry reachable: a later `take` for
    /// the old digest would find its file untouched, its recorded length
    /// still matching, and hand back a clean `Nvme(..)` — resurrecting an
    /// image the id's owner already moved past instead of reporting it
    /// gone.
    pub fn put_ram(&mut self, id: &str, digest: &str, bytes: Vec<u8>) {
        self.spilled.remove(id);
        self.next_age += 1;
        self.ram.insert(
            id.to_string(),
            RamEntry {
                digest: digest.to_string(),
                bytes,
                age: self.next_age,
            },
        );
    }

    /// Where a new image of `id` belongs in the NVMe tier, for a substrate
    /// that writes it itself. An image `id` already has is dropped: it holds
    /// less than the context about to be saved.
    pub fn new_file(&mut self, id: &str, digest: &str) -> PathBuf {
        self.drop_image(id);
        self.spill_dir.join(format!("{id}.{digest}.kvimg"))
    }

    /// Takes the image that was written, whole, to [`ImageStore::new_file`]'s
    /// path into the NVMe tier, with the tokens it holds.
    pub fn put_file(&mut self, id: &str, digest: &str, len: u64, tokens: Option<Vec<i32>>) {
        let path = self.spill_dir.join(format!("{id}.{digest}.kvimg"));
        // The engine made it. Where it is, nobody else gets at it either way.
        let _ = crate::private::close(&path);
        self.put_back(id, digest, Image::Nvme(ImageFile { path, len }));
        self.put_tokens(id, digest, tokens);
    }

    /// [`ImageStore::put_file`] for a file somewhere else than in this
    /// store's folder.
    pub fn put_file_at(
        &mut self,
        id: &str,
        digest: &str,
        path: PathBuf,
        len: u64,
        tokens: Vec<i32>,
    ) {
        // An engine can have put a file of its own in the place of ours.
        let _ = crate::private::close(&path);
        self.put_back(id, digest, Image::Nvme(ImageFile { path, len }));
        self.put_tokens(id, digest, Some(tokens));
    }

    /// Keeps the file that `id` was just loaded from, which holds `tokens`:
    /// while the conversation only grows, it stays right for its beginning.
    pub fn keep_behind(&mut self, id: &str, digest: &str, file: ImageFile, tokens: Vec<i32>) {
        let digest = digest.to_string();
        let entry = SpillEntry { digest, file };
        self.behind.insert(id.to_string(), Behind { entry, tokens });
    }

    /// The tokens in the file that [`ImageStore::keep_behind`] kept for `id`.
    pub fn behind(&self, id: &str) -> Option<&[i32]> {
        self.behind.get(id).map(|b| b.tokens.as_slice())
    }

    /// Makes that file `id`'s image again. `false`, and no such file any
    /// more, if it is not there as it was.
    pub fn behind_to_front(&mut self, id: &str) -> bool {
        let Some(Behind { entry, tokens }) = self.behind.remove(id) else {
            return false;
        };
        let on_disk = std::fs::metadata(&entry.file.path);
        let is_whole = on_disk.is_ok_and(|found| found.len() == entry.file.len);
        if is_whole {
            self.put_tokens(id, &entry.digest, Some(tokens));
            self.spilled.insert(id.to_string(), entry);
        }
        is_whole
    }

    /// What `id`'s files take on disk.
    pub fn len_in_files(&self, id: &str) -> u64 {
        let behind = self.behind.get(id).map(|b| &b.entry);
        let files = self.spilled.get(id).into_iter().chain(behind);
        files.map(|entry| entry.file.len).sum()
    }

    /// Puts an image that [`ImageStore::take`] gave out back into its tier.
    pub fn put_back(&mut self, id: &str, digest: &str, image: Image) {
        match image {
            Image::Ram(bytes) => self.put_ram(id, digest, bytes),
            Image::Nvme(file) => {
                let digest = digest.to_string();
                self.spilled
                    .insert(id.to_string(), SpillEntry { digest, file });
            }
        }
    }

    /// Moves `id`'s RAM image to the NVMe tier, writing
    /// `{id}.{digest}.kvimg` under the spill dir. An older spilled file for
    /// `id` cannot exist here: [`ImageStore::put_ram`] removed it.
    ///
    /// Returns the image's length. The RAM entry is only removed once the
    /// disk write has actually succeeded: if the write fails (out of space, I/O error, permission
    /// denied, ...) the only copy of the image must survive intact in RAM
    /// rather than being silently dropped along with the failed write.
    pub fn spill(&mut self, id: &str) -> std::io::Result<u64> {
        let entry = self.ram.get(id).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("no RAM image to spill for {id}"),
            )
        })?;

        let filename = format!("{id}.{}.kvimg", entry.digest);
        let path = self.spill_dir.join(filename);
        crate::private::write(&path, &entry.bytes)?;

        // Write succeeded — only now is it safe to move the entry out of RAM.
        let entry = self.ram.remove(id).expect("checked present above");
        let len = entry.bytes.len() as u64;

        self.put_back(id, &entry.digest, Image::Nvme(ImageFile { path, len }));
        Ok(len)
    }

    /// Best-effort removes any RAM or NVMe image parked for `id`, deleting
    /// the backing spill file if one exists. Errors deleting that file are
    /// ignored, matching [`ImageStore::put_ram`]'s existing convention —
    /// this is litter cleanup, not the source of truth.
    ///
    /// Used by [`crate::pager::Pager::remove_agent`] (Task 15's `/v1` shim
    /// deletes its ephemeral agents outright rather than suspending them),
    /// so a stray image never outlives the agent id it was tagged for.
    pub fn drop_image(&mut self, id: &str) {
        self.ram.remove(id);
        self.spilled.remove(id);
        self.behind.remove(id);
        self.put_tokens(id, "", None);
    }

    /// Fetches `id`'s image, verified against `expect_digest`.
    ///
    /// Checks the RAM tier first, then NVMe. A digest mismatch in either
    /// tier drops the stale entry and returns [`ImageFetch::StaleDigest`].
    /// An NVMe hit is only trusted once its file has the length recorded when
    /// it was written; a mismatch returns [`ImageFetch::Corrupt`] instead of
    /// handing back a truncated or padded image.
    ///
    /// The entry is gone whatever the outcome, and the file goes with the
    /// [`ImageFile`]. A caller that could not use the image yet gives it back
    /// with [`ImageStore::put_back`].
    pub fn take(&mut self, id: &str, expect_digest: &str) -> ImageFetch {
        if let Some(entry) = self.ram.remove(id) {
            if entry.digest != expect_digest {
                return ImageFetch::StaleDigest;
            }
            return ImageFetch::Found(Image::Ram(entry.bytes));
        }

        if let Some(spilled) = self.spilled.remove(id) {
            if spilled.digest != expect_digest {
                return ImageFetch::StaleDigest;
            }
            return match std::fs::metadata(&spilled.file.path) {
                Ok(on_disk) if on_disk.len() == spilled.file.len => {
                    ImageFetch::Found(Image::Nvme(spilled.file))
                }
                Ok(_) => ImageFetch::Corrupt,
                Err(_) => ImageFetch::Missing,
            };
        }

        ImageFetch::Missing
    }
}

/// Full-file blob identity for a `.gguf` file: `sha256(whole file)`.
///
/// Streams the entire file through sha256 in 1 MiB chunks (fixed reusable buffer,
/// no whole-file allocation — models can be 8+ GB). This is a pinned precondition
/// for restart-survivable images (spec 2a item 2): the digest must cover the
/// entire model, not just a prefix. That takes seconds per model, so a boot
/// reads it from `model-digests.json` for a file that has not changed
/// (`digests`).
pub fn model_digest(gguf: &Path) -> std::io::Result<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;

    let mut file = std::fs::File::open(gguf)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1024 * 1024]; // 1 MiB fixed buffer

    loop {
        let n = match file.read(&mut buffer) {
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
    }

    let digest = hasher.finalize();
    Ok(digest.iter().map(|b| format!("{b:02x}")).collect())
}
