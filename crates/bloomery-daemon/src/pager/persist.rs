//! Agents that outlive their daemon.
//!
//! Every agent has a file of its own, `{id}.json`, with all that the pager
//! has to know about it: model, window, budget, and the tokens of its
//! conversation. It is written anew after each reply and whenever the agent
//! is paged out, so it is as good after a `kill -9` as after a clean stop.
//! The next start reads the files, and the agents answer under their old ids.
//!
//! **What a conversation comes back from.** Its image, when the agent was
//! paged out and the image can still be trusted: the same model file, the
//! same engine build ([`Substrate::image_format`]), a file of the length it
//! was saved with. Otherwise from its tokens, which are read again with the
//! agent's next request, as after an engine crash (`pager::memory_loss`). A
//! clean stop saves an image for everybody. Where neither is left, because
//! the model file changed or the backend lists no tokens, the agent's next
//! request is told once that its memory is lost.
//!
//! **What does not come back.** Agents made for one `/v1` request, finished
//! chats that were kept for their next turn, and an agent nobody has used
//! for `agent_keep_days`: images take gigabytes, and nobody deletes the
//! agent of a program that is gone.
//!
//! Keeping an agent never gets in the way of using it: a file that cannot be
//! written is said in the journal, and the request goes on. Deleting one is
//! the other way round: where its file cannot be removed, the agent would be
//! back after the next start, so it is not deleted, and whoever asked hears it.
//!
//! The files are this user's alone ([`crate::private`]).

use std::path::{Path, PathBuf};

use bloomery_core::budget::Budget;
use bloomery_core::geometry::{BoundBy, Window};
use bloomery_substrate::{KvCacheType, Substrate};
use serde::{Deserialize, Serialize};

use super::journal as jrnl;
use super::roster::now;
use super::{Pager, PagerError};
use crate::agents::{Agent, AgentState, ChatSpot};

/// Counts up when a file means something else than it did. One with another
/// number is left alone: it may be a newer daemon's.
const VERSION: u32 = 1;

/// Where the files are, once [`Pager::keep_agents`] was called.
pub(super) struct AgentFiles {
    dir: PathBuf,
    /// The last write failed, and the journal says so already.
    is_failing: bool,
}

impl AgentFiles {
    fn path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.json"))
    }

    /// Whole or not at all: under another name first, then renamed.
    fn write(&self, agent: &KeptAgent) -> std::io::Result<()> {
        let path = self.path(&agent.id);
        let new = path.with_extension(UNFINISHED);
        crate::private::write(&new, &serde_json::to_vec(agent)?)?;
        std::fs::rename(&new, &path)
    }
}

/// The ending of a file that is being written. A daemon killed meanwhile
/// leaves it, with the conversation in it.
const UNFINISHED: &str = "json.new";

/// Removes the file of an agent at `path`, and what was left of writing it.
fn remove(path: &Path) -> std::io::Result<()> {
    for file in [path.with_extension(UNFINISHED), path.to_path_buf()] {
        match std::fs::remove_file(file) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
            _ => {}
        }
    }
    Ok(())
}

/// One agent, as its file has it.
#[derive(Debug, Serialize, Deserialize)]
struct KeptAgent {
    version: u32,
    id: String,
    model: String,
    /// The model file's digest: tokens and images mean nothing to another.
    digest: String,
    priority: u8,
    window: Window,
    kv_cache: String,
    budget_granted: u64,
    budget_spent: u64,
    holds_memory: bool,
    memory_lost: bool,
    chat: Option<ChatSpot>,
    /// Seconds since the epoch.
    last_used: u64,
    image: Option<KeptImage>,
    tokens: Option<Vec<i32>>,
}

#[derive(Debug, Serialize, Deserialize)]
struct KeptImage {
    bytes: u64,
    format: String,
}

impl<S: Substrate> Pager<S> {
    /// Keeps the agents of this pager in `dir` from now on, and brings back
    /// those an earlier daemon left there, except the ones unused for more
    /// than `keep_days`. Returns how many are back. With 0 days nothing is
    /// kept, and what was there goes.
    ///
    /// For the start of a daemon, after its models and engine limits are set.
    pub fn keep_agents(&mut self, dir: &Path, keep_days: u64) -> Result<usize, PagerError> {
        // Another daemon has these images, and so these agents.
        if !self.images.is_ours() {
            jrnl::degraded(
                &mut self.journal,
                "another daemon uses this data_dir: agents will not outlive this one".to_string(),
            )?;
            return Ok(0);
        }
        let mut back = 0;
        if let Err(e) = crate::private::folder(dir) {
            jrnl::degraded(
                &mut self.journal,
                format!(
                    "agents will not outlive this daemon: {}: {e}",
                    dir.display()
                ),
            )?;
        } else {
            for path in agent_files(dir) {
                back += usize::from(self.bring_back(&path, keep_days)?);
            }
            self.agent_files = (keep_days > 0).then(|| AgentFiles {
                dir: dir.to_path_buf(),
                is_failing: false,
            });
        }
        self.images.sweep_unowned();
        Ok(back)
    }

    /// The agent in the file at `path`, if it comes back.
    fn bring_back(&mut self, path: &Path, keep_days: u64) -> Result<bool, PagerError> {
        let kept = std::fs::read(path)
            .map_err(|e| e.to_string())
            .and_then(|bytes| {
                serde_json::from_slice::<KeptAgent>(&bytes).map_err(|e| e.to_string())
            })
            .and_then(|kept| match kept.version {
                VERSION => Ok(kept),
                other => Err(format!("it has version {other}")),
            });
        let kept = match kept {
            Ok(kept) => kept,
            Err(why) => {
                let what = format!("the agent in {} is not back: {why}", path.display());
                return jrnl::degraded(&mut self.journal, what).map(|()| false);
            }
        };
        let unused = now().saturating_sub(kept.last_used);
        if unused >= keep_days.saturating_mul(24 * 60 * 60) {
            let days = unused / (24 * 60 * 60);
            if let Err(e) = remove(path) {
                let what = format!(
                    "agent {} is not back, as nobody used it for {days} days, but its file {} \
                     could not be removed: {e}",
                    kept.id,
                    path.display()
                );
                return jrnl::degraded(&mut self.journal, what).map(|()| false);
            }
            let why = format!("nobody used it for {days} days");
            return jrnl::agent_removed(&mut self.journal, &kept.id, &why).map(|()| false);
        }
        let Some(digest) = self.models.get(&kept.model).map(|m| m.digest.clone()) else {
            let what = format!(
                "agent {} is not back: its model {} is not configured",
                kept.id, kept.model
            );
            return jrnl::degraded(&mut self.journal, what).map(|()| false);
        };
        let kv_cache = KvCacheType::parse(&kept.kv_cache).unwrap_or_default();

        // The card may have less room than when the window was computed, and
        // an agent whose window can never be placed again is of no use.
        let was = kept.window;
        let mut window = self.window_now(&kept.model, kv_cache, Some(was.tokens), 0)?;
        if window.tokens == was.tokens || window.bound_by == BoundBy::UserCap {
            window = was;
        }

        let same_model = kept.digest == digest;
        let format = self.substrate.image_format();
        let image = kept.image.filter(|i| same_model && i.format == format);
        let has_image = image.is_some_and(|i| self.images.adopt(&kept.id, &digest, i.bytes));
        let tokens = kept.tokens.filter(|t| same_model && !t.is_empty());
        let has_tokens = tokens.is_some();
        self.images.put_tokens(&kept.id, &digest, tokens);
        let is_back = kept.holds_memory && (has_image || has_tokens);
        let is_lost = kept.memory_lost || (kept.holds_memory && !is_back);
        let from = match (is_lost, is_back) {
            (true, _) => "lost",
            (_, false) => "nothing",
            _ if has_image => "image",
            _ => "tokens",
        };
        jrnl::agent_restored(
            &mut self.journal,
            &kept.id,
            &kept.model,
            window.tokens,
            from,
        )?;
        let kv_bytes = self.kv_reservation_bytes(&kept.model, kv_cache, window.tokens);
        let extra = self.ctx_extra_bytes(&kept.model, kv_cache, window.tokens);
        self.table.insert(Agent {
            id: kept.id,
            model: kept.model,
            priority: kept.priority,
            kv_bytes,
            reserved_bytes: kv_bytes.saturating_add(extra),
            kv_cache,
            window,
            budget: Budget::partly_spent(kept.budget_granted, kept.budget_spent),
            state: if is_back {
                AgentState::Suspended
            } else {
                AgentState::Fresh
            },
            holds_memory: is_back,
            memory_lost: is_lost,
            only_tokens: is_back && !has_image,
            chat: kept.chat.filter(|_| is_back),
            kept_chat: false,
            on_task: std::sync::Weak::new(),
            one_call: false,
            last_used: kept.last_used,
        });
        Ok(true)
    }

    /// Writes down how `id` stands, for the next start.
    pub(super) fn remember(&mut self, id: &str) {
        let Some(files) = self.agent_files.as_ref() else {
            return;
        };
        let Some(agent) = self.table.get(id).filter(|a| !a.one_call) else {
            return;
        };
        let tokens = match agent.state {
            AgentState::Resident { ctx } => self.substrate.context_tokens(ctx),
            _ => self.images.tokens(id).map(<[i32]>::to_vec),
        };
        let digest = self.models.get(&agent.model).map(|m| m.digest.clone());
        let kept = KeptAgent {
            version: VERSION,
            id: id.to_string(),
            model: agent.model.clone(),
            digest: digest.unwrap_or_default(),
            priority: agent.priority,
            window: agent.window.clone(),
            kv_cache: agent.kv_cache.as_str().to_string(),
            budget_granted: agent.budget.granted(),
            budget_spent: agent.budget.spent(),
            holds_memory: agent.holds_memory,
            memory_lost: agent.memory_lost,
            chat: agent.chat.clone(),
            last_used: agent.last_used,
            image: self.images.len_on_disk(id).map(|bytes| KeptImage {
                bytes,
                format: self.substrate.image_format(),
            }),
            tokens,
        };
        let written = files.write(&kept);
        self.say_if_failing(written, id);
    }

    /// Once for a stretch of failures: a full disk fails after every reply.
    fn say_if_failing(&mut self, written: std::io::Result<()>, id: &str) {
        let Some(files) = self.agent_files.as_mut() else {
            return;
        };
        let was_failing = std::mem::replace(&mut files.is_failing, written.is_err());
        if let Err(e) = written.as_ref().map_err(|e| e.to_string()) {
            if !was_failing {
                let what = format!("agent {id} would not outlive this daemon as it is now: {e}");
                // The journal being broken too is the next request's to find.
                let _ = jrnl::degraded(&mut self.journal, what);
            }
        }
    }

    /// Removes `id`'s file, for an agent that is about to go for good.
    pub(super) fn forget(&mut self, id: &str) -> Result<(), PagerError> {
        let Some(files) = &self.agent_files else {
            return Ok(());
        };
        let path = files.path(id);
        let Err(e) = remove(&path) else {
            return Ok(());
        };
        let failed = PagerError::NotDeleted {
            agent: id.to_string(),
            reason: format!("its file {} could not be removed: {e}", path.display()),
        };
        jrnl::degraded(&mut self.journal, failed.to_string())?;
        Err(failed)
    }

    /// Saves an image of every agent that outlives this daemon, so that the
    /// next start has it sooner than from its tokens. Nothing depends on it.
    pub(super) fn save_for_next_start(&mut self) {
        // A finished chat that waits somewhere ends with the daemon.
        let _ = self.drop_kept_chats("the daemon ends");
        if self.agent_files.is_none() {
            return;
        }
        let outlives = |a: &&Agent| !a.one_call;
        let resident = |a: &&Agent| matches!(a.state, AgentState::Resident { .. });
        let agents = self.table.iter().filter(outlives).filter(resident);
        let mut ids: Vec<_> = agents.map(|a| a.id.clone()).collect();
        ids.sort();
        for id in ids {
            // What went wrong is in the journal, and the tokens are kept.
            let _ = self.page_out(&id);
        }
        for id in self.images.in_ram() {
            if self.images.spill(&id).is_ok() {
                self.remember(&id);
            }
        }
    }
}

/// The files in `dir` that hold an agent, by name.
fn agent_files(dir: &Path) -> Vec<PathBuf> {
    let entries = std::fs::read_dir(dir).into_iter().flatten().flatten();
    let mut files: Vec<_> = entries
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
        .collect();
    files.sort();
    files
}
