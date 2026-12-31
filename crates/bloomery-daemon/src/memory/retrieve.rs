//! Retrieval — spec §3: two-stage exact match (goal hash, then per-candidate
//! fingerprint + grant gates), the status gate, and single-survivor
//! selection.
//!
//! All three gates are silent-on-failure (spec §7: "Retrieval-time hashing
//! failure on any cited file: that candidate is a mismatch (silence), not an
//! error") — a disqualified candidate is simply excluded from the survivor
//! pool, never surfaced as an error to the caller. [`retrieve`] therefore
//! cannot fail; a task with memory enabled either gets one injected episode
//! or silence (`injected: None`), never a broken task (spec §7's headline:
//! "The organ being broken can only ever produce memory-off behavior").

use std::path::Path;

use bloomery_core::grant::Grant;
use bloomery_core::journal::sha256_hex_bytes;

use super::record::{goal_hash, CitedFile, EpisodeRecord, Fingerprint};
use super::store::MemoryStore;
use crate::task::exec::PATCH_READ_CAP_BYTES;

/// The outcome of one retrieval attempt: at most one injected episode, plus
/// the number of candidates examined (survivor or not) — the pair the
/// journal stamp needs (spec §4: "what was injected ... or `silent` with
/// `candidates_checked`").
pub struct Retrieval {
    pub injected: Option<EpisodeRecord>,
    pub candidates_checked: u32,
}

/// Retrieve the best matching verified episode for `goal`, gated by `grant`.
///
/// `_cwd` is accepted for interface symmetry with the capture seam but is
/// unused here: stored `cited_files[].path` values are already
/// canonicalize-then-`display()` absolute forms minted by the capture seam
/// (Task 3's carry-note), so retrieval never needs to re-absolutize a cited
/// path against a task cwd.
pub fn retrieve(store: &MemoryStore, goal: &str, grant: &Grant, _cwd: &Path) -> Retrieval {
    let hash = goal_hash(goal);
    let mut candidates_checked: u32 = 0;
    let mut survivors: Vec<&EpisodeRecord> = Vec::new();

    for candidate in store.candidates(&hash) {
        // `candidates_checked` counts every candidate examined, survivor or
        // not (brief, Produces).
        candidates_checked += 1;

        // Status gate first: cheapest check of the three (spec §3's fourth
        // bullet), so a non-verified candidate never pays for the file IO
        // the fingerprint/grant gate below does. All three gates are AND'd
        // together, so checking status first changes nothing about which
        // candidates survive — only how much work a disqualified one costs.
        if candidate.status != "verified" {
            continue;
        }

        // Fingerprint + grant gate (spec §3): every cited file must match,
        // silently — any mismatch or IO error disqualifies the candidate,
        // never errors retrieval (spec §7).
        if candidate
            .cited_files
            .iter()
            .all(|cf| cited_file_matches(cf, grant))
        {
            survivors.push(candidate);
        }
    }

    // Selection: greatest `minted_at` wins; ties break on `episode_id`
    // descending for determinism (spec §3: "At most one episode is
    // injected: the most recently verified survivor").
    let injected = survivors
        .into_iter()
        .max_by(|a, b| {
            a.minted_at
                .cmp(&b.minted_at)
                .then_with(|| a.episode_id.cmp(&b.episode_id))
        })
        .cloned();

    Retrieval {
        injected,
        candidates_checked,
    }
}

/// One cited file's fingerprint + grant gate (spec §3).
fn cited_file_matches(cf: &CitedFile, grant: &Grant) -> bool {
    let path = Path::new(&cf.path);
    match &cf.fingerprint {
        Fingerprint::Sha256(expected_hex) => {
            // `check_read` IS the grant gate for an existing file: it
            // returns the canonical path only if `path` resolves inside a
            // granted read root (spec §3 — "every cited path must fall
            // inside the requesting grant's read roots. Memory must never
            // show an agent bytes its own grant could not have read").
            let Ok(canon) = grant.check_read(path) else {
                return false;
            };
            // Size gate before the read: every stored fingerprint was
            // minted from a file `exec_patch` had already read under its
            // own `PATCH_READ_CAP_BYTES` cap (`task/exec.rs`), so no
            // mintable fingerprint can ever describe a file bigger than
            // that. A *current* workspace file at this cited path can be
            // arbitrarily large by repeat time (log, build artifact,
            // database) — reading it whole just to compute a hash that
            // provably cannot match would be an unbounded read held under
            // the store's mutex, a real OOM vector on this appliance.
            // Treat over-cap (or unmeasurable) as the ordinary silent
            // mismatch (spec §7), not a special case.
            let Ok(meta) = std::fs::metadata(&canon) else {
                return false;
            };
            if meta.len() > PATCH_READ_CAP_BYTES as u64 {
                return false;
            }
            let Ok(bytes) = std::fs::read(&canon) else {
                return false;
            };
            sha256_hex_bytes(&bytes) == *expected_hex
        }
        Fingerprint::Absent => {
            // The grant gate still applies to an `absent` expectation (spec
            // §3), but `check_read` cannot be called here: it canonicalizes
            // `path` itself (`grant/path.rs`'s `resolve_within`), and a
            // nonexistent path has nothing to canonicalize. So the target
            // stays purely lexical — `path` is already canonical-absolute
            // (Task 3's capture seam) — but the *roots* it is compared
            // against must be canonicalized here too, to match
            // `check_read`'s own containment semantics: `check_read`
            // canonicalizes every root before comparing
            // (`bloomery_core::grant`'s `resolve_within`), so a
            // declared root that is itself non-canonical (e.g. a symlinked
            // directory) is still honored by `check_read` and must be
            // honored here too — otherwise a symlinked grant root would
            // silently miss every `absent` citation beneath it. A root that
            // fails to canonicalize (doesn't exist) is skipped, same as
            // `check_read` (spec §7: silent-on-failure).
            !path.exists()
                && grant
                    .read_roots()
                    .iter()
                    .filter_map(|r| std::fs::canonicalize(r).ok())
                    .any(|root| path.starts_with(&root))
        }
    }
}
