//! Idle models are unloaded when a request needs their room
//! (`pager::idle_models`), and nothing else is.
//!
//! One geometry throughout: a context of `WINDOW_CAP` tokens takes 56 MiB
//! (`KV_BYTES`), and there is no overhead.

mod common;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use bloomery_core::journal::{replay, Event};
use bloomery_daemon::pager::{Pager, PagerError};
use bloomery_daemon::test_support::dispatch_v1_fake;
use bloomery_substrate::fake::FakeSubstrate;
use common::pager::{fresh_dir, meta, pager_in, write_gguf};
use common::pager_weights::{MIB, WINDOW_CAP};
use serde_json::{json, Value};

/// A pager with a clock that moves on by itself, and one model for each
/// weight, called `a`, `b` and so on.
fn pager(name: &str, budget_mib: u64, weights_mib: &[u64]) -> (Pager<FakeSubstrate>, Journal) {
    let dir = fresh_dir(&format!("bloomery-idle-models-{name}"));
    let (mut p, journal, _) = pager_in(&dir, 32, Some(budget_mib * MIB));
    let now = Arc::new(AtomicU64::new(0));
    p.set_clock(Box::new(move || now.fetch_add(1, Ordering::Relaxed)));
    p.set_unload_idle_models(true);
    for (name, weights) in ["a", "b", "c", "d"].iter().zip(weights_mib) {
        let gguf = write_gguf(&dir, &format!("{name}.gguf"), name.as_bytes());
        p.register_model(name, &gguf, meta(weights * MIB), None)
            .unwrap();
    }
    (p, Journal(journal))
}

struct Journal(std::path::PathBuf);

impl Journal {
    fn unloaded(&self) -> Vec<String> {
        let events = replay(&self.0).unwrap();
        let unloaded = events.into_iter().filter_map(|e| match e {
            Event::ModelUnloaded { model } => Some(model),
            _ => None,
        });
        unloaded.collect()
    }
}

fn loaded(p: &Pager<FakeSubstrate>) -> Vec<String> {
    let models = p.status().models.into_iter();
    let mut loaded: Vec<String> = models.filter(|m| m.loaded).map(|m| m.name).collect();
    loaded.sort();
    loaded
}

/// One request on `model` by an agent that is gone afterwards.
fn use_once(p: &mut Pager<FakeSubstrate>, model: &str) -> Result<(), PagerError> {
    let id = p.create_agent(model, 100, Some(WINDOW_CAP), 10_000)?.id;
    let result = p.infer(&id, "hi", 16, None);
    p.remove_agent(&id, "test").unwrap();
    result.map(|_| ())
}

#[test]
fn a_model_nobody_uses_makes_room_for_the_next_and_comes_back() {
    let (mut p, journal) = pager("next", 320, &[200, 250]);
    use_once(&mut p, "a").unwrap();
    assert_eq!(loaded(&p), ["a"]);

    use_once(&mut p, "b").unwrap();
    assert_eq!(loaded(&p), ["b"]);
    use_once(&mut p, "a").unwrap();
    assert_eq!(loaded(&p), ["a"]);
    assert_eq!(journal.unloaded(), ["a", "b"]);
    let events = replay(&journal.0).unwrap();
    assert!(
        events.iter().any(|e| matches!(e,
            Event::SchedulerDecision { decision, .. } if decision == "unload_idle_model(a)")),
        "{events:?}"
    );
}

#[test]
fn as_few_as_it_takes_go_and_the_least_recently_used_first() {
    // 250 MiB are loaded, and 100 are free.
    let (mut p, journal) = pager("order", 350, &[50, 100, 100, 100]);
    for model in ["b", "c", "a"] {
        use_once(&mut p, model).unwrap();
    }
    // `d` lacks 56 MiB. `b` was used least recently and is enough.
    use_once(&mut p, "d").unwrap();
    assert_eq!(journal.unloaded(), ["b"]);
    // `b` lacks 56 again. `c` is next, though `a` is smaller.
    use_once(&mut p, "b").unwrap();
    assert_eq!(journal.unloaded(), ["b", "c"]);

    // No single one is enough for a model of 250, so they go in order.
    let (mut p, journal) = pager("several", 350, &[50, 100, 100, 250]);
    for model in ["b", "c", "a"] {
        use_once(&mut p, model).unwrap();
    }
    use_once(&mut p, "d").unwrap();
    assert_eq!(journal.unloaded(), ["b", "c", "a"]);
}

#[test]
fn a_model_that_has_to_stay_is_refused_around() {
    let (mut p, journal) = pager("pinned", 320, &[200, 250]);
    p.set_model_pinned("a", true).unwrap();
    use_once(&mut p, "a").unwrap();
    assert!(matches!(
        use_once(&mut p, "b"),
        Err(PagerError::Refused { .. })
    ));
    p.set_model_pinned("a", false).unwrap();

    // What a swap candidate's probe measures stays, and it displaces nobody.
    p.open_probe_window("a").unwrap();
    assert!(use_once(&mut p, "b").is_err());
    p.close_probe_window("a");
    p.open_probe_window("b").unwrap();
    assert!(use_once(&mut p, "b").is_err());
    p.close_probe_window("b");

    p.set_unload_idle_models(false);
    assert!(use_once(&mut p, "b").is_err());
    p.set_unload_idle_models(true);
    assert_eq!(journal.unloaded(), [""; 0]);

    use_once(&mut p, "b").unwrap();
    assert_eq!(journal.unloaded(), ["a"]);
}

#[test]
fn weights_that_another_process_holds_are_not_ours_to_unload() {
    let (mut p, journal) = pager("elsewhere", 320, &[200, 250]);
    p.substrate_mut().run_weights_elsewhere();
    use_once(&mut p, "a").unwrap();
    assert!(use_once(&mut p, "b").is_err());
    assert_eq!(journal.unloaded(), [""; 0]);
}

#[test]
fn an_agent_keeps_its_model_unless_the_request_outranks_it() {
    let (mut p, journal) = pager("agents", 320, &[200, 250]);
    let on = |p: &mut Pager<FakeSubstrate>, model, priority| {
        p.create_agent(model, priority, Some(WINDOW_CAP), 10_000)
            .unwrap()
            .id
    };
    let (worker, equal, higher) = (
        on(&mut p, "a", 50),
        on(&mut p, "b", 50),
        on(&mut p, "b", 60),
    );
    p.infer(&worker, "remember me", 16, None).unwrap();
    assert!(p.infer(&equal, "hi", 16, None).is_err());
    assert_eq!(loaded(&p), ["a"]);

    p.infer(&higher, "hi", 16, None).unwrap();
    assert_eq!(journal.unloaded(), ["a"]);
    // Its conversation was saved first, and is there once there is room.
    p.remove_agent(&higher, "test").unwrap();
    p.infer(&worker, "and again", 16, None).unwrap();
    assert_eq!(loaded(&p), ["a"]);
    let calls = p.substrate().calls();
    assert!(
        calls.iter().any(|c| c.starts_with("load_state")),
        "{calls:?}"
    );
}

#[test]
fn nothing_is_unloaded_for_a_request_that_does_not_fit_even_so() {
    let (mut p, journal) = pager("too-big", 320, &[40, 40, 200]);
    p.set_model_pinned("b", true).unwrap();
    use_once(&mut p, "a").unwrap();
    use_once(&mut p, "b").unwrap();
    // 320 - 200 - the pinned 40 leaves 80 MiB, where 2,048 tokens take 112.
    let id = p.create_agent("c", 100, Some(2048), 10_000).unwrap().id;
    let refused = p.infer(&id, "hi", 16, None);
    let Err(PagerError::Refused {
        needed,
        free,
        reclaimable,
        max_placeable_tokens,
        ..
    }) = refused
    else {
        panic!("{refused:?}");
    };
    assert_eq!(journal.unloaded(), [""; 0]);
    assert_eq!(
        (needed, free, reclaimable),
        (312 * MIB, 240 * MIB, 40 * MIB)
    );

    // The window it advises counts on `a`'s room, and gets it.
    let advised = max_placeable_tokens.unwrap();
    assert!((1024..2048).contains(&advised), "{advised}");
    let id = p.create_agent("c", 100, Some(advised), 10_000).unwrap().id;
    p.infer(&id, "hi", 16, None).unwrap();
    assert_eq!(journal.unloaded(), ["a"]);
}

fn chat(p: &Mutex<Pager<FakeSubstrate>>, model: &str, text: &str) -> (u16, Value) {
    let body = json!({
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": 16,
    });
    let path = "/v1/chat/completions";
    let (status, answer) = dispatch_v1_fake(p, "POST", path, &body.to_string(), None);
    (status, serde_json::from_str(&answer).unwrap())
}

/// Two models that fit beside each other with smaller windows stay loaded for
/// short chats. One that needs the whole card gets it.
#[test]
fn chats_share_the_card_until_one_needs_it_all() {
    let (mut p, journal) = pager("chats", 520, &[200, 200, 400]);
    // Finished chats are kept on the card, and must not keep their model.
    p.set_kept_chats(4);
    p.substrate_mut().set_replaces(true, true);
    let p = Mutex::new(p);

    for model in ["a", "b", "a"] {
        assert_eq!(chat(&p, model, "hi").0, 200);
    }
    assert_eq!(journal.unloaded(), [""; 0]);
    assert_eq!(loaded(&p.lock().unwrap()), ["a", "b"]);

    // 120 MiB beside `a` are 2,194 tokens. This is less than 4,096 of them.
    let long = "word ".repeat(2_400);
    let (status, answer) = chat(&p, "b", &long);
    assert_eq!(status, 200, "{answer}");
    assert_eq!(journal.unloaded(), ["a"]);

    // A third model through the same address, and back again.
    for model in ["c", "a", "b"] {
        let (status, answer) = chat(&p, model, "hi");
        assert_eq!(status, 200, "{model}: {answer}");
    }
    assert_eq!(journal.unloaded(), ["a", "b", "c"]);
}
