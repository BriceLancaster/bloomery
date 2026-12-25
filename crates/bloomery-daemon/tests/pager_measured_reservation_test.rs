//! Measured per-context reservations (`pager::measured`): once the substrate
//! reports what a context really took on the device, the pager plans against
//! that reading instead of the configured `ctx_overhead_mib`.
//!
//! Geometry is `pager_test.rs`'s "qwen" shape (`kv_per_token = 57_344`), so
//! a 1024-token context's KV is exactly 56 MiB. GPU-free: `FakeSubstrate`
//! is scripted to report a device footprint for every context it creates.

mod common;

use bloomery_core::journal::{replay, Event, Journal};
use bloomery_daemon::agents::ImageStore;
use bloomery_daemon::pager::*;
use bloomery_substrate::fake::FakeSubstrate;
use common::pager::{fresh_dir, meta, ok, write_gguf};

const MIB: u64 = 1024 * 1024;
const KV_PER_TOKEN: u64 = 57_344;
const WINDOW: u32 = 1024;
/// 1024 tokens × 57_344 B = 56 MiB.
const KV_BYTES: u64 = WINDOW as u64 * KV_PER_TOKEN;

/// A pager over a fake that reports `measured` for every context it creates
/// (`None`: it measures nothing, today's behavior).
fn measuring_pager(
    dir: &std::path::Path,
    budget: u64,
    measured: Option<u64>,
) -> (Pager<FakeSubstrate>, std::path::PathBuf) {
    let jpath = dir.join("j.jsonl");
    let journal = Journal::open(&jpath).unwrap();
    let images = ImageStore::new(&dir.join("img")).unwrap();
    let mut fake = FakeSubstrate::new();
    for _ in 0..8 {
        fake.script_reply(ok("r"));
    }
    fake.script_context_device_bytes(measured);
    let mut p = Pager::new(fake, journal, images, Box::new(move || Some(budget)));
    p.set_ctx_overhead_bytes(32 * MIB);
    let gguf = write_gguf(dir, "qwen.gguf", b"weights");
    p.register_model("qwen", &gguf, meta(100 * MIB), None)
        .unwrap();
    (p, jpath)
}

fn reserved_of(p: &Pager<FakeSubstrate>, id: &str) -> u64 {
    p.status()
        .agents
        .iter()
        .find(|a| a.id == id)
        .expect("agent listed in /status")
        .kv_bytes
}

/// The first context is placed against the configured charge; the moment it
/// exists, its reservation becomes the measured footprint and the reading is
/// journaled with both numbers.
#[test]
fn a_measured_context_replaces_the_configured_reservation() {
    let dir = fresh_dir("bloomery-measured-replaces");
    let measured = KV_BYTES + 120 * MIB;
    let (mut p, jpath) = measuring_pager(&dir, 4096 * MIB, Some(measured));

    let a1 = p.create_agent("qwen", 100, Some(WINDOW), 10_000).unwrap();
    assert_eq!(reserved_of(&p, &a1.id), KV_BYTES + 32 * MIB);
    p.infer(&a1.id, "hello", 8, None).unwrap();
    assert_eq!(reserved_of(&p, &a1.id), measured);
    assert_eq!(p.status().resident_kv_bytes, measured);

    let events = replay(&jpath).unwrap();
    assert!(
        events.iter().any(|e| matches!(e,
            Event::ReservationMeasured {
                id, model, n_ctx, measured_bytes, kv_bytes, reserved_before, reserved_bytes,
            } if id == &a1.id
                && model == "qwen"
                && *n_ctx == WINDOW
                && *measured_bytes == measured
                && *kv_bytes == KV_BYTES
                && *reserved_before == KV_BYTES + 32 * MIB
                && *reserved_bytes == measured)),
        "the measurement must be journaled with what it replaced: {events:?}"
    );
}

/// The 2a run's failure, prevented: the configured charge says two contexts
/// fit, the device says each one takes more, so the second is refused with
/// arithmetic instead of being allocated into an OOM.
#[test]
fn a_larger_measurement_refuses_what_the_configured_charge_would_have_placed() {
    let dir = fresh_dir("bloomery-measured-refuses");
    // weights 100 + two contexts at the configured 56 + 32 = 276 MiB: fits
    // 300. Two at the measured 56 + 120 = 452 MiB: does not.
    let measured = KV_BYTES + 120 * MIB;
    let (mut p, _) = measuring_pager(&dir, 300 * MIB, Some(measured));
    const { assert!(100 * MIB + 2 * (KV_BYTES + 32 * MIB) <= 300 * MIB) };

    let a1 = p.create_agent("qwen", 100, Some(WINDOW), 10_000).unwrap();
    let a2 = p.create_agent("qwen", 100, Some(WINDOW), 10_000).unwrap();
    p.infer(&a1.id, "first", 8, None).unwrap();
    match p.infer(&a2.id, "second", 8, None) {
        Err(PagerError::Refused { needed, .. }) => assert_eq!(
            needed, measured,
            "a2 was created before the measurement, and must still be planned against it"
        ),
        other => panic!("expected a refusal planned against the measurement, got {other:?}"),
    }
}

/// The other direction: a device that needs less than the configured charge
/// lets a context place that the configured number would have refused.
#[test]
fn a_smaller_measurement_places_what_the_configured_charge_would_have_refused() {
    let dir = fresh_dir("bloomery-measured-places");
    let measured = KV_BYTES + 4 * MIB;
    // Configured: 100 + 2 × 88 = 276 > 260. Measured: 100 + 2 × 60 = 220.
    let (mut p, _) = measuring_pager(&dir, 260 * MIB, Some(measured));
    const { assert!(100 * MIB + 2 * (KV_BYTES + 32 * MIB) > 260 * MIB) };

    let a1 = p.create_agent("qwen", 100, Some(WINDOW), 10_000).unwrap();
    p.infer(&a1.id, "first", 8, None).unwrap();
    let a2 = p.create_agent("qwen", 100, Some(WINDOW), 10_000).unwrap();
    assert_eq!(reserved_of(&p, &a2.id), measured);
    p.infer(&a2.id, "second", 8, None).unwrap();
    assert_eq!(p.status().resident_kv_bytes, 2 * measured);
}

/// A reading below the KV formula (a partial offload, or memory freed by
/// another process mid-allocation) never plans against less than the KV.
#[test]
fn a_measurement_below_the_kv_formula_is_floored_at_the_kv() {
    let dir = fresh_dir("bloomery-measured-floor");
    let (mut p, _) = measuring_pager(&dir, 4096 * MIB, Some(KV_BYTES / 2));
    let a1 = p.create_agent("qwen", 100, Some(WINDOW), 10_000).unwrap();
    p.infer(&a1.id, "hello", 8, None).unwrap();
    assert_eq!(reserved_of(&p, &a1.id), KV_BYTES);
}

/// A substrate that measures nothing leaves the configured charge standing
/// and journals nothing about it.
#[test]
fn no_measurement_keeps_the_configured_charge() {
    let dir = fresh_dir("bloomery-measured-none");
    let (mut p, jpath) = measuring_pager(&dir, 4096 * MIB, None);
    let a1 = p.create_agent("qwen", 100, Some(WINDOW), 10_000).unwrap();
    p.infer(&a1.id, "hello", 8, None).unwrap();
    assert_eq!(reserved_of(&p, &a1.id), KV_BYTES + 32 * MIB);
    assert!(!replay(&jpath)
        .unwrap()
        .iter()
        .any(|e| matches!(e, Event::ReservationMeasured { .. })));
}

/// Reuse across windows: a measurement at 1024 tokens bounds a 512-token
/// context from above (the extra charge never shrinks as the window grows),
/// but says nothing certain about 2048, which keeps the larger of the
/// configured charge and the 1024 measurement.
#[test]
fn a_measurement_is_reused_for_smaller_windows_and_floors_larger_ones() {
    let dir = fresh_dir("bloomery-measured-windows");
    let extra = 10 * MIB;
    let (mut p, _) = measuring_pager(&dir, 4096 * MIB, Some(KV_BYTES + extra));
    let a1 = p.create_agent("qwen", 100, Some(WINDOW), 10_000).unwrap();
    p.infer(&a1.id, "hello", 8, None).unwrap();

    let small = p.create_agent("qwen", 100, Some(512), 10_000).unwrap();
    assert_eq!(reserved_of(&p, &small.id), 512 * KV_PER_TOKEN + extra);

    let large = p.create_agent("qwen", 100, Some(2048), 10_000).unwrap();
    assert_eq!(
        reserved_of(&p, &large.id),
        2048 * KV_PER_TOKEN + 32 * MIB,
        "no measurement bounds 2048 from above, so the configured 32 MiB (larger than the \
         10 MiB measured at 1024) stands"
    );
}

/// A fresh registration starts with no measurements: new weights can mean
/// new buffers.
#[test]
fn re_registering_a_model_forgets_its_measurements() {
    let dir = fresh_dir("bloomery-measured-reregister");
    let (mut p, _) = measuring_pager(&dir, 4096 * MIB, Some(KV_BYTES + 10 * MIB));
    let a1 = p.create_agent("qwen", 100, Some(WINDOW), 10_000).unwrap();
    p.infer(&a1.id, "hello", 8, None).unwrap();
    p.suspend(&a1.id).unwrap();
    let gguf = write_gguf(&dir, "qwen.gguf", b"new weights");
    p.register_model("qwen", &gguf, meta(100 * MIB), None)
        .unwrap();
    let a2 = p.create_agent("qwen", 100, Some(WINDOW), 10_000).unwrap();
    assert_eq!(reserved_of(&p, &a2.id), KV_BYTES + 32 * MIB);
}
