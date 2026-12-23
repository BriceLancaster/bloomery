# CUDA admission truth

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Let bloomery refuse a new admission when some other process is holding VRAM, without replacing the static boot-time budget or reopening a rejected window-law design.

**Architecture:** The pager keeps the one-shot `free_vram` closure in `crates/bloomery-daemon/src/main.rs` (a live *free* read double-counts bloomery's own residents). A second, pure calculation turns a live *used* sample into external bytes: driver-used minus the bytes bloomery has already charged. Missing, unparseable, or self-contradictory samples stay `None`. `None` degrades the same way a missing free sample already does (one resident, journaled once). A measured external residual that does not fit refuses with the arithmetic. No second pager, no vLLM boot, no change to `usable_window` or `fixture_landed`.

**Tech Stack:** Existing bloomery workspace. Rust stable, edition 2021. No new crates and no new dependencies. GPU-free tests use the injectable runner already in `crates/bloomery-core/src/vram.rs`.

**Spec:** This file is the spec. It amends one standing ruling and leaves the others in force. Parent text: `docs/CARRIED-DEBT.md` "Standing rulings", `crates/bloomery-daemon/src/main.rs` (the boot-time comment), `crates/bloomery-core/src/vram.rs`, `crates/bloomery-core/src/geometry.rs`.

## Global Constraints

- Checkout this plan was written against: local `master` at `52f0f1f` (2026-09-08). GitHub `master` tip read on 2026-12-21 was `ce5a7a2` (2026-11-01, prose punctuation). Fetch and branch from current `origin/master` before editing. Do not implement on the stale checkout.
- Standing ruling that stays: the `free_vram` closure is a boot-time budget, never a live driver *free* read. `main.rs` says a live free read already excludes this pager's residents and would double-count them.
- Amendment this plan records: a live *used* sample may be read at admission time, and only to compute external bytes. It does not replace `free_vram`. It is not subtracted from `free_vram`.
- Unmeasured is `None`, never `0`. A sample whose used bytes are less than bloomery's charged bytes is `None` (the probe disagrees with the books), not a clamped zero.
- Do not re-read gates G2 or G4. Do not set `tasks_enabled` default to true. Do not change `fixture_landed`. Do not add sibling terms to `GeometryInput`. Do not shrink a window at placement time. Both of those window designs are withdrawn or rejected in `docs/CARRIED-DEBT.md` (2026-09-01).
- `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace` (GPU-free) before any commit. Commands run from the bloomery repo root.
- Journal additions only. No new action spelling. No LoRA, no flux pre-pass, no sensorium recorder, no kernel module.

## What this plan does not do

These were the other two cuts in the 2026-12-21 discussion. Reading the tree changed them.

**Context overhead is already in the window law.** `usable_window` in `geometry.rs` does `free_vram_bytes.saturating_sub(weights).saturating_sub(overhead).saturating_sub(ctx_overhead)`. The GitHub README sentence that says the window law subtracts weights and `overhead_mib` but not `ctx_overhead_mib` is behind this code. Do not add that subtraction again.

**Sibling-blind windows stay open, and the known fixes stay rejected.** `usable_window` still sizes an agent as if it were alone. `max_placeable_window` advises a refusal and changes no state. Growing `GeometryInput` with sibling charges was withdrawn. A placement-time downsize was rejected, including because it can destroy a suspended agent's KV image. A later slice has to compute the window at the moment the residency reading is valid. That slice is not this plan.

**A landed fixture is still "a patch step succeeded and the target bytes changed."** `fixture_landed` in `crates/bloomery-daemon/src/codec_probe/scoring.rs` is that conjunction, and tests pin the identity-patch case. Redefining landing as "the test command exited 0" is a new pre-registered gate. It is not a quiet edit to G4. Flux's census (k = 15 against a floor of 16, and compiles-but-wrong programs) is why that gate would be worth writing later. It is not in this plan.

**CUDA evidence is still absent from the published README.** This plan does not claim a CUDA run. Task 4 is the recording procedure, and it happens only after Tasks 1–3 are on a branch. A run that was not done is not a result.

**Kernel or bare-metal tracing is a different project.** Sensorium's userspace laws do not become a kernel module inside bloomery.

---

### Task 1: Pure external-bytes function

**Files:**
- Modify: `crates/bloomery-core/src/vram.rs`
- Test: `crates/bloomery-core/tests/vram_test.rs`

**Interfaces:**
- Consumes: nothing from later tasks. `free_vram_bytes` stays as it is.
- Produces:

```rust
/// Bytes some other occupant is holding, given one driver used-sample
/// and the bytes this pager has already charged.
///
/// `None` when the sample is missing or when `used_bytes < charged_bytes`
/// (the driver and the books disagree). Never returns a clamped zero for
/// that disagreement. A real zero is `Some(0)`: the driver used exactly
/// what bloomery charged.
pub fn external_used_bytes(used_bytes: Option<u64>, charged_bytes: u64) -> Option<u64> {
    let used = used_bytes?;
    if used < charged_bytes {
        return None;
    }
    Some(used - charged_bytes)
}
```

- [x] **Step 1: Write the failing tests.**

Add to `crates/bloomery-core/tests/vram_test.rs`:

```rust
use bloomery_core::vram::external_used_bytes;

#[test]
fn external_used_is_driver_minus_charged() {
    assert_eq!(external_used_bytes(Some(10_000), 7_000), Some(3_000));
}

#[test]
fn external_used_zero_when_the_driver_matches_the_books() {
    assert_eq!(external_used_bytes(Some(7_000), 7_000), Some(0));
}

#[test]
fn missing_used_sample_is_none() {
    assert_eq!(external_used_bytes(None, 7_000), None);
}

#[test]
fn used_below_charged_is_none_not_zero() {
    assert_eq!(external_used_bytes(Some(100), 7_000), None);
}
```

- [x] **Step 2: Run the tests and confirm they fail to compile.**

Run: `cargo test -p bloomery-core --test vram_test external_used -- --test-threads=1`

Expected: compile failure, `external_used_bytes` is not found. Not a passing skip.

- [x] **Step 3: Add the function.**

Put `external_used_bytes` in `crates/bloomery-core/src/vram.rs` next to `free_vram_bytes`, with the signature and body in Interfaces. Do not change `free_vram_bytes`.

- [x] **Step 4: Re-run.**

Run: `cargo test -p bloomery-core --test vram_test -- --test-threads=1`

Expected: the four new tests pass, and the existing `free_vram_bytes` tests still pass.

- [x] **Step 5: Commit.**

```bash
git add crates/bloomery-core/src/vram.rs crates/bloomery-core/tests/vram_test.rs
git commit -m "feat: external VRAM is driver-used minus charged bytes"
```

---

### Task 2: Parse a used-byte sample the same way free is parsed

**Files:**
- Modify: `crates/bloomery-core/src/vram.rs`
- Test: `crates/bloomery-core/tests/vram_test.rs`

**Interfaces:**
- Consumes: the runner shape of `free_vram_bytes`, `Fn(&str, &[&str]) -> std::io::Result<String>`.
- Produces:

```rust
/// One GPU's used bytes, via `nvidia-smi --query-gpu=memory.used`.
/// First line only, MiB to bytes. Missing binary, empty output, or an
/// unparseable line is `None`. Never zero-fills.
pub fn used_vram_bytes<R: Fn(&str, &[&str]) -> std::io::Result<String>>(run: R) -> Option<u64>;
```

Query arguments: `"nvidia-smi"` and `&["--query-gpu=memory.used", "--format=csv,noheader,nounits"]`. Same first-line, trim, `parse::<u64>()`, `checked_mul(1024 * 1024)` path as `free_vram_bytes`. Overflow on the multiply is `None`.

- [x] **Step 1: Write the failing tests** by copying the five `free_vram_bytes` cases in `vram_test.rs` onto `used_vram_bytes`: a single MiB line, two lines (first line wins), runner error, `"N/A"`, and the `u64::MAX` MiB line that must not wrap. Assert the runner was invoked with `memory.used`, not `memory.free`.

- [x] **Step 2: Run and confirm the compile failure.**

Run: `cargo test -p bloomery-core --test vram_test used_vram -- --test-threads=1`

Expected: `used_vram_bytes` is not found.

- [x] **Step 3: Implement `used_vram_bytes`.** Keep `free_vram_bytes` the free query. Do not merge them into one function with a boolean.

- [x] **Step 4: Re-run the whole `vram_test` file.** Expected: pass.

- [x] **Step 5: Commit.**

```bash
git add crates/bloomery-core/src/vram.rs crates/bloomery-core/tests/vram_test.rs
git commit -m "feat: probe driver-used VRAM without treating a miss as zero"
```

---

### Task 3: Refuse a new admission on a measured external residual

**Files:**
- Modify: `crates/bloomery-daemon/src/main.rs` (construct a second closure; do not change the existing `free_vram` one-shot)
- Modify: `crates/bloomery-daemon/src/pager/paging.rs` (`probe_free_vram` stays the static budget; add a sibling that samples used bytes)
- Test: a new file `crates/bloomery-daemon/tests/external_vram_test.rs` (do not append to a file already over the line ceiling)

**Interfaces:**
- Consumes: `external_used_bytes`, `used_vram_bytes`, `Pager::probe_free_vram`'s degradation (unmeasured free caps residency at one agent and journals that sentence once).
- Produces: `Pager` holds `used_vram: Box<dyn Fn() -> Option<u64> + Send>`. At the start of `place`, before the static budget is spent:

```rust
let charged = self.charged_bytes(); // weights plus resident reservations already in the books
let external = external_used_bytes((self.used_vram)(), charged);
```

`charged_bytes` is the sum the pager already uses for placement (loaded effective weights plus resident reservations). Name the existing helper if one exists; do not invent a second sum.

Behavior, pinned by tests with an injectable `used_vram` closure:

- Used sample missing, or used below charged: journal once `external vram unmeasured; residency capped at 1 agent`, and a second new agent is refused the same way an unmeasured free budget already refuses a second resident. The static `free_vram` closure is not called again.
- Used sample equals charged (`external == Some(0)`): placement proceeds on the static budget alone.
- Used sample exceeds charged, and post-boot growth plus charged plus the new demand exceeds the static total the pager already stored at boot: `place` returns the existing refusal type with bytes needed, bytes growth, and bytes charged in the detail. No context is opened. Absolute external occupancy is not compared to the free budget: boot occupancy already lowered that budget.
- An agent that is already resident is not evicted because the external sample appeared.

The `free_vram` closure passed to `Pager::new` remains `Box::new(move || probe)` with `probe` captured once at boot. The new closure calls `used_vram_bytes` on each `place`. Tests pass a fake, so they do not spawn `nvidia-smi`.

- [x] **Step 1: Write `external_vram_test.rs`** with the four behaviors above. Use the pager test harness the reservation tests already use (`crates/bloomery-daemon/tests/pager_reservation_test.rs` is the pattern: build a pager with a fake substrate and a fixed free closure).

- [x] **Step 2: Run the new test file.** Expected: fail because the pager has no `used_vram` hook.

- [x] **Step 3: Add the hook and the `place` check.** Do not read `memory.free` from this path.

- [x] **Step 4: Run** `cargo test -p bloomery-daemon --test external_vram_test --test pager_reservation_test`. Expected: pass. Then `cargo test --workspace`. Expected: pass.

- [x] **Step 5: Commit.**

```bash
git add crates/bloomery-daemon/src/main.rs crates/bloomery-daemon/src/pager/paging.rs crates/bloomery-daemon/tests/external_vram_test.rs
git commit -m "feat: refuse admission when external VRAM is measured and does not fit"
```

---

### Task 4: Record the ruling, and stop

**Files:**
- Modify: `docs/CARRIED-DEBT.md`, under "Standing rulings", one new bullet. Do not edit the static-free bullet except to point at the new one.
- Modify: the published README "Honest limits" bullet "The VRAM budget is a static boot-time read" so it states both facts: free is still one-shot; used is sampled at admission only for the external residual.
- Modify: the README bullet that says the window law does not subtract `ctx_overhead_mib`, so it matches `usable_window`. State the open remainder in the words `CARRIED-DEBT.md` already uses: the window law is blind to a resident sibling; the 2026-09-01 downsize stays rejected.

- [x] **Step 1: Add the standing-ruling bullet.**

```markdown
- **External used-sample (2026-12-21):** a live `memory.used` read is allowed
  at admission and only there. `external = used - charged`, or `None` when
  the sample is missing or `used < charged`. `None` degrades like an
  unmeasured free budget. This does not replace the boot-time free budget
  and is never subtracted from it.
```

- [x] **Step 2: Correct the two README sentences.** No new claims about CUDA, G4, or a semantic store.

- [x] **Step 3: Do not run a GPU job in this task.** A CUDA evidence note is a later file under `docs/superpowers/evidence/`, written after a real boot on this machine, with the driver sample, the charged sum, and the refusal or the admission copied from the journal. Until that file exists, the README continues to say the CUDA path has no committed evidence.

- [x] **Step 4: Commit the docs.**

```bash
git add docs/CARRIED-DEBT.md README.md
git commit -m "docs: record the external used-sample ruling"
```

## Self-review

- Spec coverage: external residual is Tasks 1–3. The standing-ruling amendment is Task 4. The window-law subtraction is explicitly not a task because `usable_window` already does it. Sibling-blindness and test-command landing are named and deferred. CUDA is a recording gap, not a code claim.
- Rejected designs are listed so a later agent does not re-propose them: live free reread, `GeometryInput` sibling terms, placement-time downsize, redefining `fixture_landed`.
- Types: `external_used_bytes(Option<u64>, u64) -> Option<u64>` and `used_vram_bytes` match across Tasks 1–3.

## Amendment (2026-12-23)

A live RTX 5080 boot found that Task 3 compared absolute `external + charged` to the boot-time free budget. Occupancy already present at boot had already lowered that free budget, so the same bytes were counted twice, and the new demand was omitted from the comparison. The corrected fit is `growth + charged + demand` against the boot-time free budget, where `growth = external - boot_external`. A missing boot used sample stays `None`.

A later 5080 rerun found that `external = used - charged` treated bloomery's own uncharged CUDA context as outside growth. External bytes are now driver used minus bloomery's own process sample (`nvidia-smi --query-compute-apps=pid,used_memory`). A successful listing that does not name bloomery's pid is a measured zero. A failed or unparseable own-process sample stays `None`.
