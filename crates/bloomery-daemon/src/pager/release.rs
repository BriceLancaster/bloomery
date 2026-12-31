//! Giving the GPU up before a swap takes it: every resident agent is saved
//! to disk and let go, and models this process holds are unloaded.
//!
//! `bloomery-swap` asks for this right after it takes the swap lock and
//! before it stops the engine (`POST /gpu/release`). Without it, a swap
//! destroys the memory of every agent that is live in Basalt.
//!
//! One agent that cannot be saved must not cost the others their memory, so
//! nothing here stops at the first failure: what went wrong is reported by
//! agent, and the swap decides. It does not retry either. The agent stays
//! resident, and if the swap goes on, its next request hears of the loss
//! (`pager::memory_loss`).

use bloomery_core::journal::AgentId;
use bloomery_substrate::Substrate;

use super::journal as jrnl;
use super::{Pager, PagerError};
use crate::agents::AgentState;

/// What [`Pager::release_gpu`] did.
#[derive(Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct GpuRelease {
    /// Agents that were resident and whose image is now saved. They load back
    /// on their next request, as do those paged out earlier, which are not
    /// listed: this call changed nothing about them.
    pub saved: Vec<AgentId>,
    /// Agents that lose their memory if the engine is stopped now.
    pub failed: Vec<Failed>,
    /// Models whose weights this process gave back.
    pub unloaded: Vec<String>,
    /// Models that would not unload, so their GPU memory is still taken.
    pub unload_failed: Vec<Failed>,
}

/// One agent or model that did not go, and why.
#[derive(Debug, PartialEq, Eq, serde::Serialize)]
pub struct Failed {
    pub name: String,
    pub reason: String,
}

impl Failed {
    fn new(name: String, reason: impl ToString) -> Self {
        Failed {
            name,
            reason: reason.to_string(),
        }
    }
}

impl<S: Substrate> Pager<S> {
    /// Saves and releases every resident agent, then unloads the models that
    /// live in this process. An agent that never had a conversation is
    /// released without being counted: it has nothing to save.
    ///
    /// Only a journal that cannot be written is an error.
    pub fn release_gpu(&mut self) -> Result<GpuRelease, PagerError> {
        self.republish_status(Some("save agents for a GPU swap".to_string()));
        let result = self.release_all();
        self.republish_status(None);
        result
    }

    fn release_all(&mut self) -> Result<GpuRelease, PagerError> {
        let mut done = GpuRelease::default();
        self.drop_kept_chats("a GPU swap needs the card")?;
        let mut residents: Vec<AgentId> = self
            .table
            .iter()
            .filter(|a| matches!(a.state, AgentState::Resident { .. }))
            .map(|a| a.id.clone())
            .collect();
        residents.sort();
        for id in residents {
            let had_memory = self.table.get(&id).is_some_and(|a| a.holds_memory);
            let mut result = self.page_out(&id);
            if result.is_err() && !had_memory {
                result = self.destroy_context(&id);
            }
            let lost = self.table.get(&id).is_some_and(|a| a.memory_lost);
            match result {
                Err(e) => done.failed.push(Failed::new(id, e)),
                Ok(()) if lost => done
                    .failed
                    .push(Failed::new(id, "its memory was already gone")),
                Ok(()) if had_memory => done.saved.push(id),
                Ok(()) => {}
            }
        }
        if self.substrate.weights_in_process() {
            let mut loaded: Vec<String> = self
                .models
                .iter()
                .filter(|(_, m)| m.handle.is_some())
                .map(|(name, _)| name.clone())
                .collect();
            loaded.sort();
            for name in loaded {
                // Pages out whoever still holds a context on it first, and so
                // refuses to free the weights under an agent that failed above.
                match self.unload_model(&name) {
                    Ok(()) => done.unloaded.push(name),
                    Err(e) => done.unload_failed.push(Failed::new(name, e)),
                }
            }
        }
        if !done.failed.is_empty() || !done.unload_failed.is_empty() {
            let names: Vec<&str> = done
                .failed
                .iter()
                .chain(&done.unload_failed)
                .map(|f| f.name.as_str())
                .collect();
            jrnl::degraded(
                &mut self.journal,
                format!(
                    "release for a GPU swap could not let go of: {}",
                    names.join(", ")
                ),
            )?;
        }
        Ok(done)
    }

    /// Saves the agents that outlive this daemon (`pager::persist`), and
    /// gives back what would outlive it by mistake: Basalt's session slots.
    /// For a daemon about to exit; nothing on this pager works after.
    pub fn close(&mut self) {
        self.save_for_next_start();
        self.substrate.close();
    }
}
