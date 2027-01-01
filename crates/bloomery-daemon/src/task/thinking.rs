//! Thinking before a task's reply (protocol §13, envelope-v7).
//!
//! A turn is two generations. The first is the thinking, which ends at
//! [`THINK_END`] or at [`MOST_TOKENS`]. The second is the reply: it reads the
//! conversation with the thinking in it, closed the way the model's format
//! closes it. Two things follow that one generation could not give:
//!
//! * A model that plans its action while it thinks writes `</action>` there,
//!   and that must not end the turn.
//! * Thinking that runs into its limit still leaves the reply all of its own
//!   tokens, and the model gets to act on what it thought so far.
//!
//! The thinking belongs to that one reply. The next step's conversation has
//! the reply without it, and takes the place of this one.

use bloomery_substrate::contract::VerifiedReply;
use bloomery_substrate::defuse::defuse_control_tokens;
use bloomery_substrate::Sampling;

use crate::chat_stops;

/// The most that one reply's thinking may take.
pub(crate) const MOST_TOKENS: u32 = 4096;

/// What ends the thinking in every format that [`close_for`] knows.
pub(crate) const THINK_END: &str = "</think>";

/// How the thinking is sampled, on an engine that can. Taking the likeliest
/// token every time makes long thinking repeat itself. With a seed the same
/// conversation still gets the same thinking, and the reply after it is
/// greedy like every other.
pub(crate) const SAMPLING: Sampling = Sampling {
    temperature: 0.6,
    top_p: None,
    top_k: None,
    min_p: None,
    presence_penalty: None,
    frequency_penalty: None,
    repetition_penalty: None,
    seed: Some(20_270_101),
};

/// The end of thinking that ran into its limit, in the model's own voice: cut
/// off in mid-sentence it would go on with that sentence.
const OUT_OF_ROOM: &str = "\n\nI have thought about this long enough. Now I give my action.";

/// How the thinking that `prompt` opens is closed, or `None` where `prompt`
/// does not end in an opened `<think>`.
pub(crate) fn close_for(prompt: &str) -> Option<&'static str> {
    if prompt.ends_with("<think>") {
        // Qwen4: nothing stands between the tags and the text.
        Some(THINK_END)
    } else if prompt.ends_with("<think>\n") {
        Some("\n</think>\n\n")
    } else {
        None
    }
}

/// What goes between the prompt that opened the thinking and the reply: what
/// the model thought, and `close`.
///
/// `vocab` holds the model's control tokens. One that it spelled out while it
/// thought must not become a turn of its own when it is read back.
pub(crate) fn closed(thought: &VerifiedReply, close: &str, vocab: &[String]) -> String {
    let text = chat_stops::strip_eos(&thought.text);
    let (said, ended) = match text.split_once(THINK_END) {
        Some((said, _)) => (said, true),
        None => (text, false),
    };
    let mut out = defuse_control_tokens(said.trim_end(), vocab);
    // A model may also end its turn in the middle of its thinking. Then it
    // has said what it had to say.
    if !ended && thought.completion_tokens >= MOST_TOKENS {
        out.push_str(OUT_OF_ROOM);
    }
    out.push_str(close);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn thought(text: &str, completion_tokens: u32) -> VerifiedReply {
        VerifiedReply {
            text: text.to_string(),
            prompt_tokens: 1,
            completion_tokens,
            duration_ms: 1,
        }
    }

    #[test]
    fn each_format_is_closed_as_its_model_closes_it() {
        assert_eq!(
            close_for("<|im_start|>assistant\n<think>"),
            Some("</think>")
        );
        assert_eq!(
            close_for("<|im_start|>assistant\n<think>\n"),
            Some("\n</think>\n\n")
        );
        for other in [
            "<|im_start|>assistant\n",
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
            "<think></think>",
            "[INST]hi[/INST]",
            "",
        ] {
            assert_eq!(close_for(other), None, "{other:?}");
        }
    }

    #[test]
    fn thinking_is_closed_however_it_ended() {
        let vocab = ["<|im_end|>".to_string()];
        let closed = |text, tokens| closed(&thought(text, tokens), "\n</think>\n\n", &vocab);
        assert_eq!(closed("It is b.\n</think>", 9), "It is b.\n</think>\n\n");
        // What an engine gives after the end is not part of it.
        assert_eq!(closed("b</think>\n\n<act", 9), "b\n</think>\n\n");
        assert_eq!(closed("", 0), "\n</think>\n\n");
        assert_eq!(closed("It is b.<|im_end|>", 9), "It is b.\n</think>\n\n");
        assert_eq!(
            closed("It is b, or", MOST_TOKENS),
            format!("It is b, or{OUT_OF_ROOM}\n</think>\n\n")
        );
        assert_eq!(closed("b</think>", MOST_TOKENS), "b\n</think>\n\n");
    }

    #[test]
    fn a_control_token_in_the_thinking_is_read_back_as_text() {
        let vocab = ["[INST]".to_string()];
        let back = closed(
            &thought("then [INST] <|im_start|>x</think>", 9),
            "</think>",
            &vocab,
        );
        assert!(
            !back.contains("[INST]") && !back.contains("<|im_start|>"),
            "{back}"
        );
        assert!(back.ends_with("x</think>"), "{back}");
    }
}
