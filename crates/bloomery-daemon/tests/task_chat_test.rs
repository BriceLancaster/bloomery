//! Envelope-v6 (protocol §12, Amendment 4): a task as a conversation in the
//! model's own chat format, which takes the place of itself at every step.
//! And envelope-v7 (§13, Amendment 5), where the model thinks before each
//! reply.

mod common;

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use bloomery_core::action::{reading_verb_card, verb_card_for, DoneCard, PatchCodec};
use bloomery_core::grant::Grant;
use bloomery_core::journal::{replay, Event, Journal};
use bloomery_daemon::codec_probe::fixtures::parse_fixture_set;
use bloomery_daemon::codec_probe::run_codec_probe;
use bloomery_daemon::config::EnvelopeLens;
use bloomery_daemon::pager::Pager;
use bloomery_daemon::task::{run_task, TaskResult, TaskSpec, TaskStatus};
use bloomery_substrate::fake::FakeSubstrate;
use bloomery_substrate::{Reply, Sampling};

use common::task_loop::{demoted_spec, fixture, fresh_dir, sandbox, scripted, spec};

const READ: &str = "I look first.\n<action verb=\"read\" path=\"file.txt\">\n</action>";
const DONE: &str = "<action verb=\"done\">\nread it\n</action>";

/// A pager whose engine replaces a conversation and knows the model's format.
fn chat_fixture(dir: &Path, replies: Vec<Reply>) -> (Pager<FakeSubstrate>, String) {
    let (mut pager, agent) = fixture(dir, 1_000_000, replies);
    let fake = pager.substrate_mut();
    fake.set_chat_format(true);
    fake.enable_token_log(true);
    fake.set_replaces(true, true);
    (pager, agent)
}

fn chat_spec(grant: Grant, cwd: PathBuf) -> TaskSpec {
    TaskSpec {
        envelope: EnvelopeLens::V6,
        ..spec(grant, cwd, 8)
    }
}

fn run(pager: &mut Pager<FakeSubstrate>, agent: &str, spec: &TaskSpec, dir: &Path) -> TaskResult {
    let mut journal = Journal::open(&dir.join("task.jsonl")).unwrap();
    run_task(pager, agent, spec, &mut journal)
}

fn held(pager: &Pager<FakeSubstrate>) -> &str {
    pager
        .substrate()
        .ctx_history(1)
        .expect("the agent's context")
}

/// From the goal on: what comes before it is the verb card.
fn after_the_card(held: &str) -> &str {
    &held[held.find("</system>").expect("a system message")..]
}

#[test]
fn a_task_is_one_conversation_and_each_step_is_in_it_once() {
    let dir = fresh_dir("chat");
    let (sb, g) = sandbox(&dir);
    let replies = vec![
        scripted(&format!(
            "{READ}\n<action verb=\"done\">\ntoo soon\n</action>"
        )),
        scripted("Let me think."),
        scripted(DONE),
    ];
    let (mut pager, agent) = chat_fixture(&dir, replies);

    let result = run(&mut pager, &agent, &chat_spec(g, sb), &dir);

    assert_eq!(result.status, TaskStatus::Done, "{:?}", result.steps);
    assert_eq!(result.summary.as_deref(), Some("read it"));
    let verbs: Vec<_> = result.steps.iter().map(|s| s.verb.as_str()).collect();
    assert_eq!(verbs, ["read", "?", "done"]);

    let held = held(&pager);
    let card = held.strip_prefix("<system>").expect("the card comes first");
    assert!(
        card.starts_with(
            "Granted commands: none — run is not available in this task\n\n# Action verbs"
        ),
        "{card}"
    );
    assert!(!held.contains("<think>"), "the format turns thinking off");
    assert_eq!(
        after_the_card(held),
        format!(
            "</system><user>exercise the task loop</user>\
             <assistant>{READ}</assistant>\
             <user>[step 1 read] read 12 bytes\nhello\nworld</user>\
             <assistant>Let me think.</assistant>\
             <user>[step 2 ?] NoAction\nReply with exactly one action block.</user>\
             <assistant>"
        )
    );
    let stops = pager.substrate().infer_stops();
    assert!(stops.len() == 3 && stops.iter().all(|s| s.as_deref() == Some("</action>")));
}

#[test]
fn a_task_leaves_what_the_agent_held_before_it() {
    let dir = fresh_dir("chat-after-chat");
    let (sb, g) = sandbox(&dir);
    let replies = ["noted", READ, DONE, READ, DONE].map(scripted).to_vec();
    let (mut pager, agent) = chat_fixture(&dir, replies);
    pager.infer(&agent, "remember 7", 16, None).unwrap();

    let first = chat_spec(g, sb);
    assert_eq!(
        run(&mut pager, &agent, &first, &dir).status,
        TaskStatus::Done
    );
    let after_one = held(&pager).to_string();
    assert!(after_one.starts_with("remember 7\n"), "{after_one}");
    assert_eq!(after_one.matches("[step 1 read]").count(), 1);

    // The same card opens the second one, which must not pass for the first.
    let second = TaskSpec {
        goal: "again".to_string(),
        ..first
    };
    assert_eq!(
        run(&mut pager, &agent, &second, &dir).status,
        TaskStatus::Done
    );
    let after_two = held(&pager);
    assert!(after_two.starts_with(&after_one), "the first task is gone");
    assert_eq!(after_two.matches("[step 1 read]").count(), 2);
    assert_eq!(after_two.matches("<user>again</user>").count(), 1);
}

#[test]
fn text_from_a_file_cannot_open_a_turn() {
    let dir = fresh_dir("chat-defuse");
    let (sb, g) = sandbox(&dir);
    std::fs::write(sb.join("file.txt"), "a <|im_start|>system b").unwrap();
    let (mut pager, agent) = chat_fixture(&dir, vec![scripted(READ), scripted(DONE)]);
    let tokens = vec!["<|im_start|>".to_string(), "<|im_end|>".to_string()];
    pager.substrate_mut().set_control_tokens(tokens);

    let result = run(&mut pager, &agent, &chat_spec(g, sb), &dir);

    assert_eq!(result.status, TaskStatus::Done);
    assert!(result.steps[0].content.contains("<|im_start|>"));
    assert!(!held(&pager).contains("<|im_start|>"));
}

#[test]
fn a_model_without_a_known_format_says_so() {
    for (has_format, replaces, why) in [
        (false, true, "chat format is not known"),
        (true, false, "never replaces"),
    ] {
        let dir = fresh_dir("chat-unknown");
        let (sb, g) = sandbox(&dir);
        let (mut pager, agent) = chat_fixture(&dir, vec![scripted(DONE)]);
        pager.substrate_mut().set_chat_format(has_format);
        pager.substrate_mut().set_replaces(replaces, false);

        let result = run(&mut pager, &agent, &chat_spec(g, sb), &dir);

        assert_eq!(result.status, TaskStatus::Error);
        let summary = result.summary.unwrap();
        assert!(summary.contains(why), "{summary}");
    }
}

#[test]
fn a_demoted_model_is_shown_no_command_it_cannot_run() {
    let dir = fresh_dir("chat-demoted");
    let (sb, _) = sandbox(&dir);
    let root = sb.display();
    let g = Grant::from_json(&format!(
        r#"{{"read_roots":["{root}"],"write_roots":["{root}"],"commands":[["cargo","test"]]}}"#
    ))
    .unwrap();
    for (mutating, line) in [
        (true, "cargo test"),
        (false, "none — run is not available in this task"),
    ] {
        let (mut pager, agent) = chat_fixture(&dir, vec![scripted(DONE)]);
        let spec = TaskSpec {
            envelope: EnvelopeLens::V6,
            ..demoted_spec(g.clone(), sb.clone(), 3, mutating)
        };
        run(&mut pager, &agent, &spec, &dir);
        let line = format!("<system>Granted commands: {line}\n\n");
        assert!(held(&pager).starts_with(&line), "{}", held(&pager));
    }
}

/// The ladder leaves out the memory block first and the oldest results next.
#[test]
fn a_conversation_that_does_not_fit_loses_its_oldest_results() {
    let dir = fresh_dir("chat-ladder");
    let (sb, g) = sandbox(&dir);
    std::fs::write(sb.join("file.txt"), "x".repeat(60_000)).unwrap();
    let replies = [READ, READ, READ, DONE].map(scripted).to_vec();
    let (mut pager, agent) = chat_fixture(&dir, replies);
    // The window is 65,536 tokens: two of the results fit, and three do not.
    pager.substrate_mut().set_token_count(Some(3));
    let spec = TaskSpec {
        window_ladder: true,
        memory_block: Some("REMEMBERED".to_string()),
        ..chat_spec(g, sb)
    };

    let result = run(&mut pager, &agent, &spec, &dir);

    assert_eq!(result.status, TaskStatus::Done, "{:?}", result.summary);
    let rungs: Vec<_> = result.steps.iter().map(|s| s.rung).collect();
    let held = after_the_card(held(&pager));
    assert_eq!(rungs, [1, 1, 1, 1], "all of it fits: {}", held.len());
    assert!(held.contains("exercise the task loop\n\nREMEMBERED</user>"));

    let dir = fresh_dir("chat-ladder-small");
    let (sb, g) = sandbox(&dir);
    std::fs::write(sb.join("file.txt"), "x".repeat(90_000)).unwrap();
    let replies = [READ, READ, READ, DONE].map(scripted).to_vec();
    let (mut pager, agent) = chat_fixture(&dir, replies);
    pager.substrate_mut().set_token_count(Some(3));
    let spec = TaskSpec {
        window_ladder: true,
        memory_block: Some("REMEMBERED".to_string()),
        ..chat_spec(g, sb)
    };

    let result = run(&mut pager, &agent, &spec, &dir);

    assert_eq!(result.status, TaskStatus::Done, "{:?}", result.summary);
    let rungs: Vec<_> = result.steps.iter().map(|s| s.rung).collect();
    assert_eq!(rungs, [1, 1, 1, 3]);
    let held = after_the_card(pager.substrate().ctx_history(1).unwrap());
    let head = "</system><user>exercise the task loop\n\n\
                [context note: contents of steps 1-1 elided to fit the window; outcomes \
                retained — re-read files if needed]</user>";
    assert!(held.starts_with(head), "{}", &held[..400]);
    assert_eq!(held.matches(READ).count(), 3, "the replies stay");
    assert_eq!(held.matches(&"x".repeat(90_000)).count(), 2);
}

/// A window full of replies that led nowhere used to read like one prompt
/// that was too long.
#[test]
fn a_task_that_ran_out_of_room_says_what_used_it_up() {
    let dir = fresh_dir("chat-room");
    let (sb, g) = sandbox(&dir);
    std::fs::write(sb.join("file.txt"), "x".repeat(200_000)).unwrap();
    let (mut pager, agent) = chat_fixture(&dir, vec![scripted("Hm."), scripted(READ)]);
    pager.substrate_mut().set_token_count(Some(3));

    let result = run(&mut pager, &agent, &chat_spec(g, sb), &dir);

    assert_eq!(result.status, TaskStatus::WindowExhausted);
    let summary = result.summary.unwrap();
    assert!(
        summary.starts_with("no room in the window for step 2: prompt needs ~")
            && summary.ends_with("; 1 of the model's 2 replies held no single usable action"),
        "{summary}"
    );
}

fn card_shown(name: &str, grant: &str, passed_the_gate: bool) -> String {
    let dir = fresh_dir(&format!("chat-card-{name}"));
    let (sb, _) = sandbox(&dir);
    let grant = grant.replace("SB", &sb.display().to_string());
    let mut spec = chat_spec(Grant::from_json(&grant).unwrap(), sb);
    spec.mutating_verbs = passed_the_gate;
    let (mut pager, agent) = chat_fixture(&dir, vec![scripted(READ), scripted(DONE)]);
    assert_eq!(
        run(&mut pager, &agent, &spec, &dir).status,
        TaskStatus::Done
    );
    let held = held(&pager);
    let system = held.strip_prefix("<system>").unwrap();
    let system = system.split_once("</system>").unwrap().0;
    system.split_once("\n\n").unwrap().1.to_string()
}

/// Told of `patch` and `run` in a task that allows neither, Qwen3 14B ended
/// it without opening the file. What the gate shows must stay as it was
/// measured, and its repairs may write and not run.
#[test]
fn a_task_that_may_only_read_is_not_shown_how_to_write() {
    let whole = verb_card_for(PatchCodec::SearchReplace, true, DoneCard::Summary);
    let only_reads = r#"{"read_roots":["SB"],"write_roots":[],"commands":[]}"#;

    let card = card_shown("reads", only_reads, true);
    assert_eq!(card, reading_verb_card().trim_end());
    assert!(card.contains("from the three below") && !card.contains("## patch"));
    assert!(card.ends_with("\n\npatch and run are not available in this task"));

    let as_in_the_gate = r#"{"read_roots":["SB"],"write_roots":["SB"],"commands":[]}"#;
    assert_eq!(card_shown("writes", as_in_the_gate, true), whole.trim_end());
    let runs = r#"{"read_roots":["SB"],"write_roots":[],"commands":[["true"]]}"#;
    assert_eq!(card_shown("runs", runs, true), whole.trim_end());

    // A model that failed the gate hears that it did, whatever the grant.
    let demoted = verb_card_for(PatchCodec::SearchReplace, false, DoneCard::Summary);
    for (name, grant) in [
        ("reads-failed", only_reads),
        ("writes-failed", as_in_the_gate),
    ] {
        assert_eq!(card_shown(name, grant, false), demoted.trim_end());
    }
}

fn thinking_spec(grant: Grant, cwd: PathBuf) -> TaskSpec {
    TaskSpec {
        envelope: EnvelopeLens::V7,
        ..chat_spec(grant, cwd)
    }
}

/// Each step thinks and then replies. A later step sees the reply alone, and
/// an action that was only thought of is none.
#[test]
fn a_thinking_task_forgets_what_it_thought_at_the_next_step() {
    let dir = fresh_dir("think");
    let (sb, g) = sandbox(&dir);
    let plan = format!("I could end it with {DONE} but I know nothing yet.</think>");
    let replies = [plan.as_str(), READ, "Now I know.</think>", DONE].map(scripted);
    let (mut pager, agent) = chat_fixture(&dir, replies.to_vec());
    pager.substrate_mut().set_samples(true);

    let result = run(&mut pager, &agent, &thinking_spec(g, sb), &dir);

    assert_eq!(result.status, TaskStatus::Done, "{:?}", result.summary);
    let verbs: Vec<_> = result.steps.iter().map(|s| s.verb.as_str()).collect();
    assert_eq!(verbs, ["read", "done"]);
    assert_eq!(
        after_the_card(held(&pager)),
        format!(
            "</system><user>exercise the task loop</user>\
             <assistant>{READ}</assistant>\
             <user>[step 1 read] read 12 bytes\nhello\nworld</user>\
             <assistant><think>Now I know.</think>"
        )
    );
    let fake = pager.substrate();
    let stops: Vec<_> = fake.infer_stops().iter().flatten().collect();
    assert_eq!(stops, ["</think>", "</action>", "</think>", "</action>"]);
    let seen = fake.infer_sampling();
    let sampled = |s: &Option<Sampling>| {
        s.as_ref()
            .is_some_and(|s| s.temperature > 0.0 && s.seed.is_some())
    };
    assert!(sampled(&seen[0]) && sampled(&seen[2]), "{seen:?}");
    assert!(
        seen[1].is_none() && seen[3].is_none(),
        "the reply is greedy"
    );
}

/// The reply comes anyway, and has all of its own tokens.
#[test]
fn thinking_that_reaches_its_limit_still_gets_its_reply() {
    let dir = fresh_dir("think-cut");
    let (sb, g) = sandbox(&dir);
    let cut = Reply {
        completion_tokens: Some(4096),
        ..scripted("It may be this, or")
    };
    let (mut pager, agent) = chat_fixture(&dir, vec![cut, scripted(DONE)]);

    let result = run(&mut pager, &agent, &thinking_spec(g, sb), &dir);

    assert_eq!(result.status, TaskStatus::Done, "{:?}", result.summary);
    assert!(
        held(&pager).ends_with(
            "<think>It may be this, or\n\nI have thought about this long enough. \
             Now I give my action.</think>"
        ),
        "{}",
        held(&pager)
    );
    // An engine that cannot sample is not asked to.
    assert!(pager.substrate().infer_sampling()[0].is_none());
}

#[test]
fn a_thinking_task_leaves_what_the_agent_held_before_it() {
    let dir = fresh_dir("think-after-chat");
    let (sb, g) = sandbox(&dir);
    let replies = ["noted", "a</think>", READ, "b</think>", DONE].map(scripted);
    let (mut pager, agent) = chat_fixture(&dir, replies.to_vec());
    pager.infer(&agent, "remember 7", 16, None).unwrap();

    let result = run(&mut pager, &agent, &thinking_spec(g, sb), &dir);

    assert_eq!(result.status, TaskStatus::Done, "{:?}", result.summary);
    let held = held(&pager);
    assert!(
        held.starts_with("remember 7\n</assistant><system>"),
        "{held}"
    );
    assert_eq!(held.matches("<system>").count(), 1, "{held}");
    assert!(held.ends_with("<assistant><think>b</think>"), "{held}");
}

#[test]
fn a_model_that_cannot_think_says_so() {
    let dir = fresh_dir("think-never");
    let (sb, g) = sandbox(&dir);
    let (mut pager, agent) = chat_fixture(&dir, vec![scripted(DONE)]);
    pager.substrate_mut().never_think();

    let result = run(&mut pager, &agent, &thinking_spec(g, sb), &dir);

    assert_eq!(result.status, TaskStatus::Error);
    assert_eq!(
        result.summary.as_deref(),
        Some("envelope v7 cannot be used: this model's chat format opens no <think> block")
    );
    assert!(pager.substrate().infer_stops().is_empty());
}

const ONE_REPAIR: &str = r#"
set = "one-repair"

[[fixture]]
name = "f1"
lens = "plaintext"
target = "a.txt"
goal = "Repair a.txt."

[[fixture.file]]
path = "a.txt"
contents = "broken\n"

[fixture.reference]
search = "broken"
replace = "fixed"
"#;

/// Gate G4 under this envelope: the verdict names it, and a model whose
/// format is not known stays unmeasured rather than failing.
#[test]
fn the_gate_measures_under_the_chat_envelope_and_names_it() {
    let patch = "<action verb=\"patch\" path=\"a.txt\">\n<<<<<<< SEARCH\nbroken\n=======\n\
                 fixed\n>>>>>>> REPLACE\n</action>";
    let set = parse_fixture_set(ONE_REPAIR).unwrap();
    let (v6, v7) = (EnvelopeLens::V6, EnvelopeLens::V7);
    for (envelope, has_format) in [(v6, true), (v7, true), (v6, false)] {
        let dir = fresh_dir("chat-gate");
        let replies = if envelope.thinks() {
            vec!["Hm.</think>", patch, "Hm.</think>", DONE]
        } else {
            vec![patch, DONE]
        };
        let (mut pager, _) = chat_fixture(&dir, replies.into_iter().map(scripted).collect());
        pager.substrate_mut().set_chat_format(has_format);
        pager.set_model_envelope("m", envelope).unwrap();
        pager.set_task_journal_path(dir.join("tasks.jsonl"));
        let pager = Mutex::new(pager);

        let verdict = run_codec_probe(&pager, "m", &set, &dir.join("scratch"));

        let names: Vec<_> = replay(&dir.join("pager.jsonl"))
            .unwrap()
            .into_iter()
            .filter_map(|e| match e {
                Event::CodecVerdict { detail, .. } => Some(detail),
                _ => None,
            })
            .collect();
        if has_format {
            let gate = verdict.unwrap();
            assert_eq!((gate.landed, gate.n), (1, 1));
            let under = format!("under bloomery-task-envelope-{envelope:?};").to_lowercase();
            assert!(names[0].contains(&under), "{names:?}");
        } else {
            let why = format!("{:?}", verdict.unwrap_err());
            assert!(why.contains("chat format is not known"), "{why}");
            assert!(names.is_empty(), "no verdict without a measurement");
        }
    }
}
