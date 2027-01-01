//! Live check that a chat which goes on in the context of its last request
//! reads only what is new, and answers as one that is read from its start.
//!
//! Same gating as `llama_live_test.rs`: `#[ignore]`d, `BLOOMERY_LIVE=1`,
//! `BLOOMERY_TEST_GGUF=/path/to/model.gguf`, `--features llama`. Worth a run
//! on a model with a running state (a hybrid one) as well as on a plain one,
//! because the two take the end of a cache back in different ways.
#![cfg(feature = "llama")]

use std::cell::Cell;

use bloomery_substrate::{
    llama::LlamaSubstrate, ChatTurn, CtxHandle, InferOptions, ModelHandle, Reply, StopFlag,
    Substrate, SubstrateError,
};

const WINDOW: u32 = 2048;

type Chat = Vec<(&'static str, String)>;

fn prompt(s: &LlamaSubstrate, m: ModelHandle, chat: &Chat) -> String {
    let turn = |(role, content): &(&'static str, String)| -> String {
        // A model file without a format still has to be testable.
        format!("{role}: {content}\n")
    };
    let turns: Vec<_> = chat
        .iter()
        .map(|(role, content)| ChatTurn { role, content })
        .collect();
    match s.format_chat(m, &turns, false) {
        Some(prompt) => prompt.text,
        None => chat.iter().map(turn).collect::<String>() + "assistant:",
    }
}

/// The whole of `prompt` in `c`, and how much of it was not read.
fn say(
    s: &mut LlamaSubstrate,
    c: CtxHandle,
    prompt: &str,
    stop: Option<&StopFlag>,
) -> (Result<Reply, SubstrateError>, u32) {
    let reused = Cell::new(None);
    let mut opts = InferOptions::new(12);
    opts.replaces_from = Some(0);
    opts.reused = Some(&reused);
    opts.stop_flag = stop;
    let mut pieces = 0;
    let mut hear = |_: &str| {
        pieces += 1;
        if let Some(stop) = stop.filter(|_| pieces == 2) {
            stop.stop();
        }
    };
    opts.on_text = Some(&mut hear);
    (s.infer_with(c, prompt, opts), reused.get().unwrap_or(0))
}

#[test]
#[ignore]
fn live_a_chat_goes_on_where_it_was_and_answers_the_same() {
    if std::env::var("BLOOMERY_LIVE").as_deref() != Ok("1") {
        eprintln!("SKIPPED: BLOOMERY_LIVE unset");
        return;
    }
    let gguf = std::env::var("BLOOMERY_TEST_GGUF").expect("set BLOOMERY_TEST_GGUF");
    let mut s = LlamaSubstrate::new().unwrap();
    let m = s.load_model(std::path::Path::new(&gguf), 99).unwrap();
    let kept = s.create_context(m, WINDOW).unwrap();
    assert!(s.can_replace());

    let mut chat: Chat = vec![
        ("system", "You are brief and exact. ".repeat(12)),
        ("user", "Name three rivers in Europe.".to_string()),
    ];
    for (turn, question) in ["And in Africa?", "Which one is longest?", "Thanks!"]
        .into_iter()
        .enumerate()
    {
        let text = prompt(&s, m, &chat);
        let same = s.shared_prefix(kept, &text).unwrap();
        let (reply, reused) = say(&mut s, kept, &text, None);
        let reply = reply.unwrap();

        let cold = s.create_context(m, WINDOW).unwrap();
        let (fresh, none) = say(&mut s, cold, &text, None);
        let fresh = fresh.unwrap();
        eprintln!(
            "turn {turn}: {} prompt tokens, {reused} of them not read; {} ms against {} ms",
            reply.prompt_tokens.unwrap(),
            reply.duration_ms,
            fresh.duration_ms
        );
        assert_eq!(none, 0);
        assert_eq!(reply.text, fresh.text, "turn {turn}");
        assert_eq!(reply.prompt_tokens, fresh.prompt_tokens);
        assert_eq!(s.context_tokens(kept), s.context_tokens(cold));
        s.destroy_context(cold).unwrap();

        // Everything up to the last reply but for a few tokens.
        assert!(reused as usize <= same.shared);
        assert!(reused as usize + 24 >= same.shared, "{reused} of {same:?}");
        assert_eq!(reused > 0, turn > 0);

        // A template can write an older reply differently than the model did,
        // so the end of the cache has to go.
        let written = if turn == 1 { "Well: " } else { "" }.to_string() + &reply.text;
        chat.push(("assistant", written));
        chat.push(("user", question.to_string()));
    }

    // A reply that was stopped, then another question in its place.
    let stop = StopFlag::new();
    let text = prompt(&s, m, &chat);
    let (stopped, _) = say(&mut s, kept, &text, Some(&stop));
    if !matches!(stopped, Err(SubstrateError::Stopped)) {
        eprintln!("the reply ended before it could be stopped");
    }
    chat.last_mut().unwrap().1 = "No, the shortest?".to_string();
    let text = prompt(&s, m, &chat);
    let (after, reused) = say(&mut s, kept, &text, None);
    let cold = s.create_context(m, WINDOW).unwrap();
    let (fresh, _) = say(&mut s, cold, &text, None);
    eprintln!("after a stopped reply: {reused} tokens not read");
    assert_eq!(after.unwrap().text, fresh.unwrap().text);

    // A chat put after other words, twice: what came before it stays.
    let c = s.create_context(m, WINDOW).unwrap();
    s.infer(c, "The password is heron.", 4, None).unwrap();
    let before = s.context_tokens(c).unwrap();
    for _ in 0..2 {
        let mut opts = InferOptions::new(4);
        opts.replaces_from = Some(before.len());
        s.infer_with(c, " Say it.", opts).unwrap();
        let held = s.context_tokens(c).unwrap();
        assert_eq!(held[..before.len()], before[..]);
        assert!(held.len() > before.len());
    }
    let once = s.create_context(m, WINDOW).unwrap();
    assert!(s.prefill_tokens(once, &before).unwrap());
    s.infer(once, " Say it.", 4, None).unwrap();
    assert_eq!(s.context_tokens(c), s.context_tokens(once));

    // Too long for the window: refused, and nothing is lost.
    let held = s.context_tokens(kept);
    let (refused, _) = say(&mut s, kept, &"word ".repeat(4000), None);
    assert!(refused.is_err());
    assert_eq!(s.context_tokens(kept), held);
}
