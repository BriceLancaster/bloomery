/// Probe free VRAM in bytes via nvidia-smi.
///
/// The injectable runner allows tests to pass mock output without spawning processes.
/// The real caller will pass a runner that invokes:
/// `nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits`
///
/// Returns `Some(bytes)` if the query succeeds and output is parseable as MiB,
/// or `None` if the binary is missing, output is empty, or unparseable.
/// Never returns 0 — unmeasured is `None`.
pub fn free_vram_bytes<R: Fn(&str, &[&str]) -> std::io::Result<String>>(run: R) -> Option<u64> {
    let output = run(
        "nvidia-smi",
        &["--query-gpu=memory.free", "--format=csv,noheader,nounits"],
    )
    .ok()?;

    // Take first line and trim
    let first_line = output.lines().next()?.trim();

    // Parse as u64 MiB, multiply by 1024*1024 to get bytes (checked for overflow)
    first_line.parse::<u64>().ok()?.checked_mul(1024 * 1024)
}

/// One GPU's used bytes, via `nvidia-smi --query-gpu=memory.used`.
/// First line only, MiB to bytes. Missing binary, empty output, or an
/// unparseable line is `None`. Never zero-fills.
pub fn used_vram_bytes<R: Fn(&str, &[&str]) -> std::io::Result<String>>(run: R) -> Option<u64> {
    let output = run(
        "nvidia-smi",
        &["--query-gpu=memory.used", "--format=csv,noheader,nounits"],
    )
    .ok()?;

    // Take first line and trim
    let first_line = output.lines().next()?.trim();

    // Parse as u64 MiB, multiply by 1024*1024 to get bytes (checked for overflow)
    first_line.parse::<u64>().ok()?.checked_mul(1024 * 1024)
}

/// One process's GPU used bytes, via `nvidia-smi --query-compute-apps`.
///
/// A successful listing that does not name `pid` is a measured zero: that
/// process currently holds no compute memory. A missing binary, a failed
/// query, or an unparseable row for `pid` is `None`. Never zero-fills a
/// failed sample.
pub fn process_vram_bytes<R: Fn(&str, &[&str]) -> std::io::Result<String>>(
    run: R,
    pid: u32,
) -> Option<u64> {
    let output = run(
        "nvidia-smi",
        &[
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
    )
    .ok()?;

    let mut found = 0u64;
    let mut saw_pid = false;
    for line in output.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let (pid_text, mem_text) = line.split_once(',')?;
        let row_pid = pid_text.trim().parse::<u32>().ok()?;
        if row_pid != pid {
            // A foreign row still has to parse, or the listing is untrustworthy.
            mem_text.trim().parse::<u64>().ok()?;
            continue;
        }
        let mib = mem_text.trim().parse::<u64>().ok()?;
        found = found.saturating_add(mib.checked_mul(1024 * 1024)?);
        saw_pid = true;
    }
    if saw_pid {
        Some(found)
    } else {
        Some(0)
    }
}

/// Bytes some other occupant is holding, given one driver used-sample
/// and the bytes the caller accounts for itself (its own process's memory,
/// in `bloomery-swap`, the one caller).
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
