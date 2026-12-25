//! Admission refuses a new resident when a live used-sample shows another
//! process holding VRAM the static boot budget cannot cover.
//!
//! The `free_vram` closure stays the one-shot budget. These tests inject a
//! fake `used_vram` sample, so they never spawn `nvidia-smi`. Geometry is
//! the shared qwen shape with `window_cap = 1024`, so one context reserves
//! exactly `KV_BYTES`.

mod common;

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use bloomery_core::journal::{replay, Event};
use bloomery_daemon::agents::ImageStore;
use bloomery_daemon::pager::*;
use bloomery_substrate::fake::FakeSubstrate;
use common::pager::{fresh_dir, meta, ok, write_gguf};

const MIB: u64 = 1024 * 1024;
const WINDOW_CAP: u32 = 1024;
/// 1024 tokens × 57_344 B = 56 MiB.
const KV_BYTES: u64 = 1024 * 57_344;
const WEIGHTS: u64 = 200 * MIB;
const BUDGET: u64 = 400 * MIB;

fn substrate_calls(p: &Pager<FakeSubstrate>, needle: &str) -> usize {
    p.substrate()
        .calls()
        .iter()
        .filter(|c| c.as_str() == needle)
        .count()
}

fn agent_state(p: &Pager<FakeSubstrate>, id: &str) -> String {
    p.status()
        .agents
        .iter()
        .find(|a| a.id == id)
        .expect("agent in status")
        .state
        .to_string()
}

fn pager_with_probes(
    dir: &std::path::Path,
    replies: usize,
    used: Arc<dyn Fn() -> Option<u64> + Send + Sync>,
) -> (Pager<FakeSubstrate>, std::path::PathBuf, Arc<AtomicUsize>) {
    pager_with_budget(dir, replies, BUDGET, 0, used)
}

fn pager_with_budget(
    dir: &std::path::Path,
    replies: usize,
    budget: u64,
    boot_used: u64,
    used: Arc<dyn Fn() -> Option<u64> + Send + Sync>,
) -> (Pager<FakeSubstrate>, std::path::PathBuf, Arc<AtomicUsize>) {
    let jpath = dir.join("j.jsonl");
    let journal = bloomery_core::journal::Journal::open(&jpath).unwrap();
    let imgdir = dir.join("img");
    let images = ImageStore::new(&imgdir).unwrap();
    let mut fake = FakeSubstrate::new();
    for _ in 0..replies {
        fake.script_reply(ok("r"));
    }
    let free_calls = Arc::new(AtomicUsize::new(0));
    let free_calls_clone = Arc::clone(&free_calls);
    let mut p = Pager::new(
        fake,
        journal,
        images,
        Box::new(move || {
            free_calls_clone.fetch_add(1, Ordering::SeqCst);
            Some(budget)
        }),
    );
    p.set_boot_used_bytes(Some(boot_used));
    p.set_used_vram(Box::new(move || used()));
    p.set_own_vram(Box::new(|| Some(0)));
    (p, jpath, free_calls)
}

fn pager_with_own(
    dir: &std::path::Path,
    replies: usize,
    budget: u64,
    boot_external: u64,
    used: Arc<dyn Fn() -> Option<u64> + Send + Sync>,
    own: Arc<dyn Fn() -> Option<u64> + Send + Sync>,
) -> (Pager<FakeSubstrate>, std::path::PathBuf, Arc<AtomicUsize>) {
    let (mut p, jpath, free_calls) = pager_with_budget(dir, replies, budget, boot_external, used);
    p.set_own_vram(Box::new(move || own()));
    (p, jpath, free_calls)
}

fn register_qwen(p: &mut Pager<FakeSubstrate>, dir: &std::path::Path) {
    let gguf = write_gguf(dir, "qwen.gguf", b"weights");
    p.register_model("qwen", &gguf, meta(WEIGHTS), None)
        .unwrap();
}

/// Missing used sample: journal the external-unmeasured sentence once, admit
/// the first agent, refuse a second that cannot evict the first, and do not
/// re-read the static free budget during those placements.
#[test]
fn missing_used_sample_caps_residency_at_one_and_does_not_reread_free() {
    let dir = fresh_dir("bloomery-external-vram-missing");
    let used = Arc::new(|| None);
    let (mut p, jpath, free_calls) = pager_with_probes(&dir, 2, used);
    register_qwen(&mut p, &dir);

    let a1 = p
        .create_agent("qwen", 100, Some(WINDOW_CAP), 10_000)
        .unwrap();
    let a2 = p
        .create_agent("qwen", 50, Some(WINDOW_CAP), 10_000)
        .unwrap();
    let free_after_create = free_calls.load(Ordering::SeqCst);

    p.infer(&a1.id, "hello from a1", 16, None)
        .expect("unmeasured external still admits the first resident");
    match p.infer(&a2.id, "hello from a2", 16, None) {
        Err(PagerError::Refused { .. }) => {}
        other => {
            panic!("expected second resident refused under external-unmeasured cap, got {other:?}")
        }
    }

    assert_eq!(
        free_calls.load(Ordering::SeqCst),
        free_after_create,
        "place must not call the static free_vram closure again when the used sample is missing"
    );
    assert_eq!(agent_state(&p, &a1.id), "resident");
    assert_eq!(agent_state(&p, &a2.id), "fresh");

    let events = replay(&jpath).unwrap();
    let degraded = events
        .iter()
        .filter(|e| {
            matches!(e, Event::Degraded { reason } if reason == "external vram unmeasured; residency capped at 1 agent")
        })
        .count();
    assert_eq!(degraded, 1, "said once, not once per placement");
}

/// Own process memory above the driver total is the probe disagreeing
/// with itself: `None`, never a clamped zero, and the same cap of one.
#[test]
fn used_below_charged_is_unmeasured_and_caps_residency_at_one() {
    let dir = fresh_dir("bloomery-external-vram-below-charged");
    let used_sample = Arc::new(AtomicU64::new(0));
    let own_sample = Arc::new(AtomicU64::new(0));
    let used_clone = Arc::clone(&used_sample);
    let own_clone = Arc::clone(&own_sample);
    let used = Arc::new(move || Some(used_clone.load(Ordering::SeqCst)));
    let own = Arc::new(move || Some(own_clone.load(Ordering::SeqCst)));
    let (mut p, jpath, free_calls) = pager_with_own(&dir, 2, BUDGET, 0, used, own);
    register_qwen(&mut p, &dir);

    let a1 = p
        .create_agent("qwen", 100, Some(WINDOW_CAP), 10_000)
        .unwrap();
    let a2 = p
        .create_agent("qwen", 50, Some(WINDOW_CAP), 10_000)
        .unwrap();

    p.infer(&a1.id, "hello from a1", 16, None).unwrap();
    used_sample.store(100, Ordering::SeqCst);
    own_sample.store(200, Ordering::SeqCst);
    let free_after_first = free_calls.load(Ordering::SeqCst);
    match p.infer(&a2.id, "hello from a2", 16, None) {
        Err(PagerError::Refused { .. }) => {}
        other => panic!("expected refusal when own memory exceeds the driver total, got {other:?}"),
    }
    assert_eq!(
        free_calls.load(Ordering::SeqCst),
        free_after_first,
        "place must not call the static free_vram closure again when used is below charged"
    );

    let events = replay(&jpath).unwrap();
    let degraded = events
        .iter()
        .filter(|e| {
            matches!(e, Event::Degraded { reason } if reason == "external vram unmeasured; residency capped at 1 agent")
        })
        .count();
    assert_eq!(degraded, 1);
}

/// Driver used equals bloomery's books: external is `Some(0)`, and placement
/// proceeds on the static budget alone.
#[test]
fn used_equal_to_charged_places_on_the_static_budget() {
    let dir = fresh_dir("bloomery-external-vram-zero");
    let used_sample = Arc::new(AtomicU64::new(0));
    let own_sample = Arc::new(AtomicU64::new(0));
    let used_clone = Arc::clone(&used_sample);
    let own_clone = Arc::clone(&own_sample);
    let used = Arc::new(move || Some(used_clone.load(Ordering::SeqCst)));
    let own = Arc::new(move || Some(own_clone.load(Ordering::SeqCst)));
    let (mut p, _, _) = pager_with_own(&dir, 2, BUDGET, 0, used, own);
    register_qwen(&mut p, &dir);

    let a1 = p
        .create_agent("qwen", 100, Some(WINDOW_CAP), 10_000)
        .unwrap();
    let a2 = p
        .create_agent("qwen", 50, Some(WINDOW_CAP), 10_000)
        .unwrap();

    used_sample.store(0, Ordering::SeqCst);
    own_sample.store(0, Ordering::SeqCst);
    p.infer(&a1.id, "hello from a1", 16, None)
        .expect("empty books and used 0 means external 0");

    let charged_after_a1 = WEIGHTS + KV_BYTES;
    used_sample.store(charged_after_a1, Ordering::SeqCst);
    own_sample.store(charged_after_a1, Ordering::SeqCst);
    p.infer(&a2.id, "hello from a2", 16, None)
        .expect("external 0 leaves the static budget in charge, and both contexts fit");

    assert_eq!(agent_state(&p, &a1.id), "resident");
    assert_eq!(agent_state(&p, &a2.id), "resident");
}

/// Measured external residual that does not fit beside current charges
/// refuses with the arithmetic. No context is opened, and the already
/// resident agent is not evicted.
#[test]
fn measured_external_that_does_not_fit_refuses_without_opening_a_context() {
    let dir = fresh_dir("bloomery-external-vram-refuse");
    let used_sample = Arc::new(AtomicU64::new(0));
    let own_sample = Arc::new(AtomicU64::new(0));
    let used_clone = Arc::clone(&used_sample);
    let own_clone = Arc::clone(&own_sample);
    let used = Arc::new(move || Some(used_clone.load(Ordering::SeqCst)));
    let own = Arc::new(move || Some(own_clone.load(Ordering::SeqCst)));
    let (mut p, jpath, _) = pager_with_own(&dir, 2, BUDGET, 0, used, own);
    register_qwen(&mut p, &dir);

    let a1 = p
        .create_agent("qwen", 100, Some(WINDOW_CAP), 10_000)
        .unwrap();
    let a2 = p
        .create_agent("qwen", 50, Some(WINDOW_CAP), 10_000)
        .unwrap();

    used_sample.store(0, Ordering::SeqCst);
    own_sample.store(0, Ordering::SeqCst);
    p.infer(&a1.id, "hello from a1", 16, None).unwrap();

    let charged = WEIGHTS + KV_BYTES;
    let external = 200 * MIB;
    assert!(
        charged + KV_BYTES <= BUDGET,
        "precondition: without the external residual, a2 would fit on the static budget"
    );
    assert!(
        external + charged + KV_BYTES > BUDGET,
        "precondition: growth plus charged plus the new demand exceeds the boot-time total"
    );
    used_sample.store(charged + external, Ordering::SeqCst);
    own_sample.store(charged, Ordering::SeqCst);

    let creates_before = substrate_calls(&p, "create_context");
    let needed = KV_BYTES;
    match p.infer(&a2.id, "hello from a2", 16, None) {
        Err(PagerError::Refused {
            needed: got_needed, ..
        }) => {
            assert_eq!(got_needed, needed);
        }
        other => panic!("expected Refused when external VRAM does not fit, got {other:?}"),
    }

    assert_eq!(
        substrate_calls(&p, "create_context"),
        creates_before,
        "no context is opened on the external-residual refusal path"
    );
    assert_eq!(
        agent_state(&p, &a1.id),
        "resident",
        "an already resident agent is not evicted because the external sample appeared"
    );
    assert_eq!(agent_state(&p, &a2.id), "fresh");

    let events = replay(&jpath).unwrap();
    let detail = events.iter().find_map(|e| match e {
        Event::Refusal { id, detail, .. } if id == &a2.id => Some(detail.clone()),
        _ => None,
    });
    let detail = detail.expect("refusal journaled for a2");
    assert!(
        detail.contains(&format!("needed {needed} B")),
        "detail must name bytes needed: {detail}"
    );
    assert!(
        detail.contains(&format!("growth {external} B")),
        "detail must name post-boot growth: {detail}"
    );
    assert!(
        detail.contains(&format!("charged {charged} B")),
        "detail must name bytes charged: {detail}"
    );
}

/// Other processes already held VRAM at boot. That occupancy already lowered
/// the boot-time free budget, so it must not be counted again as growth.
/// A first admission that fits in the remaining room is admitted.
#[test]
fn occupancy_already_present_at_boot_does_not_refuse_a_fitting_admission() {
    let dir = fresh_dir("bloomery-external-vram-boot-occupied");
    // Live-run shape, scaled: boot free is the budget, boot used is large.
    let budget = 830 * MIB;
    let boot_used = 15_026 * MIB;
    let demand = WEIGHTS + KV_BYTES;
    assert!(
        demand <= budget,
        "precondition: the first admission fits in the remaining boot-time room"
    );

    let used_sample = Arc::new(AtomicU64::new(boot_used));
    let used_sample_clone = Arc::clone(&used_sample);
    let used = Arc::new(move || Some(used_sample_clone.load(Ordering::SeqCst)));
    let (mut p, _, _) = pager_with_budget(&dir, 1, budget, boot_used, used);
    register_qwen(&mut p, &dir);

    let a1 = p
        .create_agent("qwen", 100, Some(WINDOW_CAP), 10_000)
        .unwrap();
    p.infer(&a1.id, "hello from a1", 16, None)
        .expect("boot occupancy already reduced free VRAM; a fitting admission must proceed");
    assert_eq!(agent_state(&p, &a1.id), "resident");
}

/// Outside VRAM grows after boot by enough that charged plus the new demand
/// no longer fits in the remaining room. Refuse and journal the arithmetic,
/// including the demand the old comparison omitted.
#[test]
fn post_boot_growth_that_leaves_no_room_for_demand_refuses() {
    let dir = fresh_dir("bloomery-external-vram-growth");
    let boot_used = 15_026 * MIB;
    let used_sample = Arc::new(AtomicU64::new(boot_used));
    let own_sample = Arc::new(AtomicU64::new(0));
    let used_clone = Arc::clone(&used_sample);
    let own_clone = Arc::clone(&own_sample);
    let used = Arc::new(move || Some(used_clone.load(Ordering::SeqCst)));
    let own = Arc::new(move || Some(own_clone.load(Ordering::SeqCst)));
    let (mut p, jpath, _) = pager_with_own(&dir, 2, BUDGET, boot_used, used, own);
    register_qwen(&mut p, &dir);

    let a1 = p
        .create_agent("qwen", 100, Some(WINDOW_CAP), 10_000)
        .unwrap();
    let a2 = p
        .create_agent("qwen", 50, Some(WINDOW_CAP), 10_000)
        .unwrap();

    used_sample.store(boot_used, Ordering::SeqCst);
    own_sample.store(0, Ordering::SeqCst);
    p.infer(&a1.id, "hello from a1", 16, None)
        .expect("no growth yet, and a1 fits in the boot-time budget");

    let charged = WEIGHTS + KV_BYTES;
    let growth = 100 * MIB;
    assert!(
        growth + charged <= BUDGET,
        "precondition: growth plus charged still fits, so a check that omits demand would admit"
    );
    assert!(
        growth + charged + KV_BYTES > BUDGET,
        "precondition: growth plus charged plus a2's demand does not fit"
    );
    assert!(
        charged + KV_BYTES <= BUDGET,
        "precondition: without the growth, a2 would fit on the static budget"
    );
    used_sample.store(boot_used + charged + growth, Ordering::SeqCst);
    own_sample.store(charged, Ordering::SeqCst);

    let needed = KV_BYTES;
    match p.infer(&a2.id, "hello from a2", 16, None) {
        Err(PagerError::Refused {
            needed: got_needed, ..
        }) => {
            assert_eq!(got_needed, needed);
        }
        other => panic!(
            "expected Refused when post-boot growth leaves no room for demand, got {other:?}"
        ),
    }

    assert_eq!(agent_state(&p, &a1.id), "resident");
    assert_eq!(agent_state(&p, &a2.id), "fresh");

    let events = replay(&jpath).unwrap();
    let detail = events.iter().find_map(|e| match e {
        Event::Refusal { id, detail, .. } if id == &a2.id => Some(detail.clone()),
        _ => None,
    });
    let detail = detail.expect("refusal journaled for a2");
    assert!(
        detail.contains(&format!("needed {needed} B")),
        "detail must name bytes needed: {detail}"
    );
    assert!(
        detail.contains(&format!("growth {growth} B")),
        "detail must name post-boot growth: {detail}"
    );
    assert!(
        detail.contains(&format!("charged {charged} B")),
        "detail must name bytes charged: {detail}"
    );
}

/// Bloomery's own post-boot GPU memory, such as a CUDA context that is not
/// yet in `charged`, must not be counted as external growth.
#[test]
fn bloomery_own_post_boot_gpu_memory_is_not_external_growth() {
    let dir = fresh_dir("bloomery-external-vram-own-context");
    let demand = WEIGHTS + KV_BYTES;
    let budget = demand + MIB;
    let own = 264 * MIB;
    assert!(
        demand <= budget,
        "precondition: the demand alone fits the boot-time budget"
    );
    assert!(
        own + demand > budget,
        "precondition: counting own memory as growth would refuse"
    );

    let used_sample = Arc::new(AtomicU64::new(0));
    let own_sample = Arc::new(AtomicU64::new(0));
    let used_clone = Arc::clone(&used_sample);
    let own_clone = Arc::clone(&own_sample);
    let used = Arc::new(move || Some(used_clone.load(Ordering::SeqCst)));
    let own_fn = Arc::new(move || Some(own_clone.load(Ordering::SeqCst)));
    let (mut p, _, _) = pager_with_own(&dir, 1, budget, 0, used, own_fn);
    register_qwen(&mut p, &dir);

    let a1 = p
        .create_agent("qwen", 100, Some(WINDOW_CAP), 10_000)
        .unwrap();
    used_sample.store(own, Ordering::SeqCst);
    own_sample.store(own, Ordering::SeqCst);
    p.infer(&a1.id, "hello from a1", 16, None)
        .expect("bloomery's own post-boot GPU memory is not external growth");
    assert_eq!(agent_state(&p, &a1.id), "resident");
}

/// Real outside growth after boot is still counted, even when bloomery also
/// holds its own post-boot GPU memory.
#[test]
fn outside_growth_is_still_counted_beside_bloomery_own_memory() {
    let dir = fresh_dir("bloomery-external-vram-outside-beside-own");
    let own = 264 * MIB;
    let outside = 388 * MIB;
    let used_sample = Arc::new(AtomicU64::new(0));
    let own_sample = Arc::new(AtomicU64::new(0));
    let used_clone = Arc::clone(&used_sample);
    let own_clone = Arc::clone(&own_sample);
    let used = Arc::new(move || Some(used_clone.load(Ordering::SeqCst)));
    let own_fn = Arc::new(move || Some(own_clone.load(Ordering::SeqCst)));
    let (mut p, jpath, _) = pager_with_own(&dir, 2, BUDGET, 0, used, own_fn);
    register_qwen(&mut p, &dir);

    let a1 = p
        .create_agent("qwen", 100, Some(WINDOW_CAP), 10_000)
        .unwrap();
    let a2 = p
        .create_agent("qwen", 50, Some(WINDOW_CAP), 10_000)
        .unwrap();

    used_sample.store(own, Ordering::SeqCst);
    own_sample.store(own, Ordering::SeqCst);
    p.infer(&a1.id, "hello from a1", 16, None)
        .expect("own memory alone is not growth");

    let charged = WEIGHTS + KV_BYTES;
    assert!(
        outside + charged + KV_BYTES > BUDGET,
        "precondition: outside growth plus charged plus demand does not fit"
    );
    used_sample.store(own + charged + outside, Ordering::SeqCst);
    own_sample.store(own + charged, Ordering::SeqCst);

    match p.infer(&a2.id, "hello from a2", 16, None) {
        Err(PagerError::Refused { .. }) => {}
        other => panic!("expected refusal when outside growth still counts, got {other:?}"),
    }
    assert_eq!(agent_state(&p, &a1.id), "resident");

    let events = replay(&jpath).unwrap();
    let detail = events.iter().find_map(|e| match e {
        Event::Refusal { id, detail, .. } if id == &a2.id => Some(detail.clone()),
        _ => None,
    });
    let detail = detail.expect("refusal journaled for a2");
    assert!(
        detail.contains(&format!("growth {outside} B")),
        "detail must name outside growth, not bloomery's own memory: {detail}"
    );
}

/// The external check must not get in front of eviction. With no outside
/// growth and a budget for one context, a higher-priority agent still takes
/// the room from a lower-priority one.
#[test]
fn a_wired_used_sample_still_lets_a_higher_priority_agent_evict() {
    let dir = fresh_dir("bloomery-external-vram-evict");
    let used = Arc::new(|| Some(0));
    let (mut p, _, _) = pager_with_budget(&dir, 2, WEIGHTS + KV_BYTES, 0, used);
    register_qwen(&mut p, &dir);
    let low = p
        .create_agent("qwen", 50, Some(WINDOW_CAP), 10_000)
        .unwrap();
    let high = p
        .create_agent("qwen", 100, Some(WINDOW_CAP), 10_000)
        .unwrap();

    p.infer(&low.id, "hello", 16, None).unwrap();
    p.infer(&high.id, "hello", 16, None)
        .expect("evicting the lower-priority agent makes room");

    assert_eq!(agent_state(&p, &low.id), "suspended");
    assert_eq!(agent_state(&p, &high.id), "resident");
}

/// Outside growth still counts when eviction is possible: if the room freed
/// is not enough beside the growth, refuse and leave the resident alone.
#[test]
fn growth_that_eviction_cannot_cover_refuses_without_evicting() {
    let dir = fresh_dir("bloomery-external-vram-evict-short");
    let used_sample = Arc::new(AtomicU64::new(0));
    let used_clone = Arc::clone(&used_sample);
    let used = Arc::new(move || Some(used_clone.load(Ordering::SeqCst)));
    let (mut p, jpath, _) = pager_with_budget(&dir, 2, WEIGHTS + KV_BYTES, 0, used);
    register_qwen(&mut p, &dir);
    let low = p
        .create_agent("qwen", 50, Some(WINDOW_CAP), 10_000)
        .unwrap();
    let high = p
        .create_agent("qwen", 100, Some(WINDOW_CAP), 10_000)
        .unwrap();

    p.infer(&low.id, "hello", 16, None).unwrap();
    used_sample.store(MIB, Ordering::SeqCst);
    assert!(matches!(
        p.infer(&high.id, "hello", 16, None),
        Err(PagerError::Refused { .. })
    ));
    assert_eq!(agent_state(&p, &low.id), "resident");
    let named = replay(&jpath).unwrap().iter().any(|e| {
        matches!(e, Event::Refusal { detail, .. } if detail.contains(&format!("growth {MIB} B")))
    });
    assert!(named, "the refusal names the outside growth");
}

/// A GPU swap restarts Basalt under a new PID. Its memory is still
/// bloomery's own, so admission after the swap must match before it.
#[test]
fn basalt_restarted_under_a_new_pid_is_not_external_growth() {
    use bloomery_daemon::basalt_boot::live_basalt_bytes;
    use std::sync::atomic::AtomicU32;

    let dir = fresh_dir("bloomery-external-vram-new-pid");
    let basalt_bytes = 14_848 * MIB;
    let budget = basalt_bytes + 642 * MIB;
    let running_pid = Arc::new(AtomicU32::new(100));
    let pid = Arc::clone(&running_pid);
    let own = Arc::new(move || {
        let live = pid.load(Ordering::SeqCst);
        let sum = |pids: &[u32]| {
            Some(if pids.contains(&live) {
                basalt_bytes
            } else {
                0
            })
        };
        live_basalt_bytes(true, || vec![live], sum)
    });
    let used = Arc::new(move || Some(basalt_bytes));
    let (mut p, _, _) = pager_with_own(&dir, 2, budget, 0, used, own);
    let gguf = write_gguf(&dir, "qwen.gguf", b"weights");
    p.register_model("qwen", &gguf, meta(8_540 * MIB), None)
        .unwrap();
    let before = p
        .create_agent("qwen", 100, Some(WINDOW_CAP), 10_000)
        .unwrap();
    let after = p
        .create_agent("qwen", 100, Some(WINDOW_CAP), 10_000)
        .unwrap();

    p.infer(&before.id, "hello", 16, None).unwrap();
    running_pid.store(200, Ordering::SeqCst);
    p.infer(&after.id, "hello", 16, None)
        .expect("the restarted Basalt is not outside growth");
}

/// The unmeasured sentence is said per stretch, not once per boot: a used
/// sample that comes back ends the stretch, and the next miss (a swap that
/// made `nvidia-smi` fail for a while, say) is said again. A stretch that
/// goes on is said again, rate-limited, with what went unsaid.
#[test]
fn each_unmeasured_stretch_is_journaled_and_a_long_one_is_said_again() {
    let dir = fresh_dir("bloomery-external-vram-stretches");
    let sample: Arc<std::sync::Mutex<Option<u64>>> = Arc::new(std::sync::Mutex::new(None));
    let sample_clone = Arc::clone(&sample);
    let used = Arc::new(move || *sample_clone.lock().unwrap());
    let (mut p, jpath, _) = pager_with_probes(&dir, 8, used);
    let clock = Arc::new(AtomicU64::new(0));
    let t = Arc::clone(&clock);
    p.set_clock(Box::new(move || t.load(Ordering::SeqCst)));
    register_qwen(&mut p, &dir);
    let a = p
        .create_agent("qwen", 100, Some(WINDOW_CAP), 100_000)
        .unwrap();
    let suspend_and_infer = |p: &mut Pager<FakeSubstrate>| {
        p.infer(&a.id, "hello", 16, None).unwrap();
        p.suspend(&a.id).unwrap();
    };

    suspend_and_infer(&mut p); // stretch 1 starts: said
    suspend_and_infer(&mut p); // same stretch, moments later: not said
    *sample.lock().unwrap() = Some(0);
    suspend_and_infer(&mut p); // measured: stretch 1 is over
    *sample.lock().unwrap() = None;
    suspend_and_infer(&mut p); // stretch 2 starts: said again
    clock.store(11 * 60 * 1000, Ordering::SeqCst);
    suspend_and_infer(&mut p); // stretch 2 goes on past the interval: said again

    let reasons: Vec<String> = replay(&jpath)
        .unwrap()
        .into_iter()
        .filter_map(|e| match e {
            Event::Degraded { reason } if reason.starts_with("external vram") => Some(reason),
            _ => None,
        })
        .collect();
    assert_eq!(
        reasons,
        vec![
            "external vram unmeasured; residency capped at 1 agent".to_string(),
            "external vram unmeasured; residency capped at 1 agent".to_string(),
            "external vram still unmeasured; residency capped at 1 agent (0 more unmeasured \
             readings since this was last said)"
                .to_string(),
        ],
    );
}
