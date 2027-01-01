//! The next turn of a `/v1` chat goes on in the context that still holds the
//! last one, and a chat that an agent already remembers is not told to it
//! twice (`pager::reuse`). GPU-free, against a `FakeSubstrate` whose tokens
//! are the bytes of what it was sent.

mod common;

use std::path::PathBuf;
use std::sync::Mutex;

use bloomery_core::journal::{replay, Event};
use bloomery_daemon::pager::Pager;
use bloomery_daemon::test_support::dispatch_v1_fake;
use bloomery_substrate::fake::FakeSubstrate;
use common::pager::{fresh_dir, meta, pager_in, write_gguf};
use serde_json::{json, Value};

type Shared = Mutex<Pager<FakeSubstrate>>;

const TOKEN: u64 = 57_344;
const RULES: &str = "be kind and brief";

/// Model `m` with room for contexts of 4,096 tokens in all, twice.
fn setup(tag: &str, rewinds: bool) -> (Shared, PathBuf) {
    let dir = fresh_dir(tag);
    let (mut p, journal, _) = pager_in(&dir, 40, Some(TOKEN * 8_192 + 1));
    let s = p.substrate_mut();
    s.enable_token_log(true);
    s.set_chat_format(true);
    s.set_replaces(true, rewinds);
    p.set_kept_chats(4);
    for name in ["m", "other"] {
        let gguf = write_gguf(&dir, &format!("{name}.gguf"), name.as_bytes());
        p.register_model(name, &gguf, meta(1), None).unwrap();
    }
    (Mutex::new(p), journal)
}

fn turns(texts: &[&str]) -> Value {
    let role = |i| if i % 2 == 0 { "user" } else { "assistant" };
    let turn = |(i, text): (usize, &&str)| json!({"role": role(i), "content": text});
    texts.iter().enumerate().map(turn).collect()
}

fn ask(pager: &Shared, texts: &[&str], agent: Option<&str>) -> Value {
    let body = json!({"model": "m", "messages": turns(texts), "max_tokens": 16});
    send(pager, body, agent)
}

fn send(pager: &Shared, body: Value, agent: Option<&str>) -> Value {
    let path = "/v1/chat/completions";
    let (status, answer) = dispatch_v1_fake(pager, "POST", path, &body.to_string(), agent);
    assert_eq!(status, 200, "{answer}");
    serde_json::from_str(&answer).unwrap()
}

fn cached(answer: &Value) -> Option<u64> {
    answer["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64()
}

/// What each context holds, the oldest first.
fn held(pager: &Shared) -> Vec<String> {
    let p = pager.lock().unwrap();
    (1..40)
        .filter_map(|c| p.substrate().ctx_history(c).map(str::to_string))
        .collect()
}

fn opened(pager: &Shared) -> usize {
    pager.lock().unwrap().substrate().create_n_ctx().len()
}

/// The agents, with whether each is a kept chat.
fn agents(pager: &Shared) -> Vec<(String, bool)> {
    let status = pager.lock().unwrap().status();
    let agents = status.agents.into_iter();
    agents.map(|a| (a.id, a.kept_chat)).collect()
}

fn format(texts: &[&str]) -> String {
    let role = |i| if i % 2 == 0 { "user" } else { "assistant" };
    let turn = |(i, text): (usize, &&str)| format!("<{0}>{text}</{0}>", role(i));
    texts.iter().enumerate().map(turn).collect::<String>() + "<assistant>"
}

#[test]
fn a_follow_up_reads_only_what_is_new() {
    let (pager, journal) = setup("bloomery-reuse-follow-up", true);
    let first = ask(&pager, &[RULES], None);
    assert_eq!(cached(&first), Some(0));
    let chat = [RULES, "ok", "and now?"];
    let second = ask(&pager, &chat, None);
    assert_eq!(cached(&second), Some(format(&[RULES]).len() as u64));
    assert_eq!(held(&pager), [format(&chat)]);
    assert_eq!(opened(&pager), 1, "no second context");
    assert!(matches!(&agents(&pager)[..], [(_, true)]));

    let events = replay(&journal).unwrap();
    let reused = events.iter().filter_map(|e| match e {
        Event::InferCompleted { reused_tokens, .. } => Some(*reused_tokens),
        _ => None,
    });
    assert_eq!(
        reused.collect::<Vec<_>>(),
        [Some(0), Some(format(&[RULES]).len() as u32)]
    );
}

#[test]
fn another_chat_leaves_a_kept_one_alone_while_there_is_room() {
    let (pager, _) = setup("bloomery-reuse-two", true);
    ask(&pager, &[RULES], None);
    ask(&pager, &["a very different matter"], None);
    assert_eq!(held(&pager).len(), 2);
    // Each goes on in its own.
    let a = ask(&pager, &[RULES, "ok", "more"], None);
    let b = ask(&pager, &["a very different matter", "ok", "more"], None);
    assert!(cached(&a) > Some(20) && cached(&b) > Some(20));
    assert_eq!(opened(&pager), 2);
}

/// Kept chats are a convenience. Whatever else wants the room gets it at
/// once, without the wait or the refusal that an agent would mean. Without
/// RAM for saved images nothing is saved for them
/// (`api_v1_chats_in_ram_test.rs` has it with).
#[test]
fn a_kept_chat_makes_room_for_anything_else() {
    type Need = fn(&Shared);
    let needs: [(&str, Need); 5] = [
        ("agent", |pager| {
            let mut p = pager.lock().unwrap();
            for _ in 0..2 {
                // The lowest priority there is still comes first.
                let id = p.create_agent("m", 0, None, 1_000).unwrap().id;
                p.infer(&id, "hi", 8, None).unwrap();
            }
        }),
        ("release", |pager| {
            let released = pager.lock().unwrap().release_gpu().unwrap();
            assert!(released.saved.is_empty() && released.failed.is_empty());
        }),
        ("unload", |pager| {
            pager.lock().unwrap().unload_model("m").unwrap()
        }),
        ("limit", |pager| {
            pager.lock().unwrap().set_kept_chats(1);
            let body = json!({"model": "other", "messages": turns(&["x"]), "max_tokens": 4});
            send(pager, body, None);
        }),
        ("suspend", |pager| {
            let kept = agents(pager)[0].0.clone();
            pager.lock().unwrap().suspend(&kept).unwrap();
        }),
    ];
    for (what, need) in needs {
        let (pager, journal) = setup(&format!("bloomery-reuse-room-{what}"), true);
        pager.lock().unwrap().set_image_ram_bytes(0);
        ask(&pager, &[RULES], None);
        let kept = agents(&pager)[0].0.clone();
        need(&pager);
        assert!(agents(&pager).iter().all(|(id, _)| *id != kept), "{what}");
        let calls = pager.lock().unwrap().substrate().calls().to_vec();
        assert!(calls.iter().all(|c| !c.starts_with("save_state")), "{what}");
        let events = replay(&journal).unwrap();
        let refused = |e: &&Event| matches!(e, Event::Refusal { .. });
        assert_eq!(events.iter().filter(refused).count(), 0, "{what}");
        // And the chat goes on all the same.
        ask(&pager, &[RULES, "ok", "more"], None);
    }
}

/// Only a chat goes on in a kept chat, and nobody can name one.
#[test]
fn a_kept_chat_is_no_agent_to_use() {
    let (pager, _) = setup("bloomery-reuse-private", true);
    ask(&pager, &[RULES], None);
    let kept = agents(&pager)[0].0.clone();
    assert!(pager.lock().unwrap().infer(&kept, "hi", 8, None).is_err());
    let body = json!({"model": "m", "messages": turns(&["hi"])}).to_string();
    let path = "/v1/chat/completions";
    let (status, _) = dispatch_v1_fake(&pager, "POST", path, &body, Some(&kept));
    assert_eq!(status, 404);
    assert_eq!(held(&pager), [format(&[RULES])]);
}

#[test]
fn nothing_is_kept_where_it_would_save_nothing() {
    for (tag, rewinds, most) in [("off", true, 0), ("rereads", false, 4)] {
        let (pager, _) = setup(&format!("bloomery-reuse-none-{tag}"), rewinds);
        pager.lock().unwrap().set_kept_chats(most);
        ask(&pager, &[RULES], None);
        assert_eq!(agents(&pager), [], "{tag}");
        ask(&pager, &[RULES, "ok", "more"], None);
        assert_eq!(opened(&pager), 2, "{tag}");
    }
}

/// A kept chat's window was sized to the card as it was then. A turn that is
/// too long for it gets the window that fits now.
#[test]
fn a_chat_that_has_outgrown_its_window_gets_a_new_one() {
    let dir = fresh_dir("bloomery-reuse-window");
    let (mut p, _, _) = pager_in(&dir, 8, Some(TOKEN * 4_096));
    let s = p.substrate_mut();
    s.enable_token_log(true);
    s.set_replaces(true, true);
    p.set_kept_chats(4);
    for (name, weights) in [("m", 1), ("other", TOKEN * 3_000)] {
        let gguf = write_gguf(&dir, &format!("{name}.gguf"), name.as_bytes());
        p.register_model(name, &gguf, meta(weights), None).unwrap();
    }
    let pager = Mutex::new(p);
    let body = json!({"model": "other", "messages": turns(&["x"]), "max_tokens": 4});
    send(&pager, body, None);
    ask(&pager, &[RULES], None);
    pager.lock().unwrap().unload_model("other").unwrap();
    let windows = |pager: &Shared| pager.lock().unwrap().substrate().create_n_ctx().to_vec();
    assert_eq!(windows(&pager)[1..], [1_095]);

    ask(&pager, &[RULES, "ok", "short"], None);
    assert_eq!(opened(&pager), 2, "it still fits");
    ask(&pager, &[RULES, "ok", &"w".repeat(2_000)], None);
    assert_eq!(windows(&pager)[1..], [1_095, 4_095]);
}

/// The fault this repairs: from the second request on, an agent held the
/// first turn twice, then three times.
#[test]
fn an_agent_is_not_told_its_chat_twice() {
    for rewinds in [true, false] {
        let (pager, _) = setup(&format!("bloomery-reuse-header-{rewinds}"), rewinds);
        let agent = {
            let mut p = pager.lock().unwrap();
            let id = p.create_agent("m", 100, None, 1_000).unwrap().id;
            p.infer(&id, "you are Ada", 8, None).unwrap();
            id
        };
        let id = agent.as_str();
        let agent = Some(id);
        let mut chat = vec!["hi"];
        for next in ["how are you?", "good", "bye"] {
            ask(&pager, &chat, agent);
            let sent = format!("you are Ada\n</assistant>{}", format(&chat));
            assert_eq!(held(&pager), [sent]);
            chat.extend(["ok", next]);
        }

        // One message is a new turn, as it always was.
        ask(&pager, &["alone"], agent);
        assert!(held(&pager)[0].contains("good"));
        assert!(held(&pager)[0].ends_with(&format(&["alone"])));

        // What the agent did in between is not taken from it.
        pager
            .lock()
            .unwrap()
            .infer(id, "note HERON", 8, None)
            .unwrap();
        ask(&pager, &["alone", "ok", "still there?"], agent);
        assert!(held(&pager)[0].contains("note HERON"));
    }
}

/// What need not be read again is not charged again.
#[test]
fn an_agent_pays_for_what_is_read() {
    let (pager, _) = setup("bloomery-reuse-budget", true);
    let id = {
        let mut p = pager.lock().unwrap();
        p.create_agent("m", 100, None, 1_000).unwrap().id
    };
    // The fake counts 8 prompt tokens and 4 more for each reply, and says
    // that all 8 were there the second time.
    ask(&pager, &[RULES], Some(&id));
    ask(&pager, &[RULES, "ok", "more"], Some(&id));
    let status = pager.lock().unwrap().status();
    assert_eq!(status.agents[0].budget_spent, 12 + 4);
}
