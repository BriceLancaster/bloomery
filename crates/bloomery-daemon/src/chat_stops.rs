//! Removes leaked turns from `/v1` chat replies.
//!
//! The fallback template writes turns as `{role}: {content}\n`, so a model
//! that runs past its own turn can emit another `user:` or `bot:` turn. Words
//! like `system:` are also ordinary text ("Operating system: Linux"), and
//! cutting those silently loses part of the answer. A marker on its own line
//! start is always a turn. Anywhere else it needs evidence: the text after it
//! repeats a message from this request, or starts the reply over.

/// Default `/v1` stop when the caller does not pass `stop`: the start of the
/// next turn in the fallback template. The substrate takes one stop string,
/// so other leaks are removed from the returned text by [`strip_chat_stops`].
pub const DEFAULT_CHAT_STOP: &str = "\nuser:";

/// Roles a leaked turn can open with. `bot` is a spelling some models use for
/// `assistant`.
const CHAT_ROLES: &[&str] = &["user", "assistant", "system", "bot"];

/// Special tokens native Basalt infer can leak into `Reply::text`.
/// llama.cpp already renders control tokens as empty pieces.
const CHAT_EOS_TOKENS: &[&str] = &["<|endoftext|>", "<|im_end|>"];

/// Cuts `text` at the first leaked EOS token or turn. `turns` holds the
/// request's `(role, content)` messages. A reply without a leak is unchanged.
pub fn strip_chat_stops(text: &str, turns: &[(&str, &str)]) -> String {
    let body = strip_eos(text);
    match first_leaked_turn(body, turns) {
        Some(idx) => body[..idx].trim_end().to_string(),
        None => body.to_string(),
    }
}

/// Cuts `text` at the first leaked EOS token. This is all a reply to the
/// model's own template needs: its turns are control tokens, so `user:` in
/// such a reply is always ordinary text.
pub fn strip_eos(text: &str) -> &str {
    if let Some(idx) = CHAT_EOS_TOKENS.iter().filter_map(|t| text.find(t)).min() {
        return text[..idx].trim_end();
    }
    // Mistral's EOS is also how HTML ends struck-out text, so it counts only
    // as the last thing in a reply, and only where it closes nothing.
    match text.strip_suffix("</s>") {
        Some(body) if text.matches("</s>").count() > text.matches("<s>").count() => body.trim_end(),
        _ => text,
    }
}

/// Drops the thinking block that Mistral 5 opens itself, also when the
/// template asked for none. One the token limit cut has no answer after it.
pub fn strip_thinking(text: &str) -> &str {
    match text.trim_start().strip_prefix("[THINK]") {
        Some(block) => block
            .split_once("[/THINK]")
            .map_or("", |(_, answer)| answer.trim_start()),
        None => text,
    }
}

fn first_leaked_turn(text: &str, turns: &[(&str, &str)]) -> Option<usize> {
    CHAT_ROLES
        .iter()
        .filter_map(|role| {
            let marker = format!("{role}:");
            text.match_indices(marker.as_str())
                .map(|(idx, _)| idx)
                .find(|&idx| is_leaked_turn(text, idx, role, turns))
        })
        .min()
}

fn is_leaked_turn(text: &str, idx: usize, role: &str, turns: &[(&str, &str)]) -> bool {
    let before = &text[..idx];
    if before.trim().is_empty() || before.ends_with('\n') {
        return true;
    }
    if !before.ends_with(char::is_whitespace) {
        return false;
    }
    let after = text[idx + role.len() + 1..].trim_start();
    if role == "user" || role == "system" {
        return repeats_message(after, role, turns);
    }
    repeats_message(after, "assistant", turns) || starts_over(before, after)
}

fn repeats_message(after: &str, role: &str, turns: &[(&str, &str)]) -> bool {
    turns.iter().any(|(turn_role, content)| {
        let content = content.trim();
        *turn_role == role && !content.is_empty() && after.starts_with(content)
    })
}

/// True when a second attempt at the same answer follows the marker, as in
/// `1. dog\n2. cat bot:\n1. fish`: both begin with the same word.
fn starts_over(before: &str, after: &str) -> bool {
    match (
        before.split_whitespace().next(),
        after.split_whitespace().next(),
    ) {
        (Some(first), Some(again)) => first == again,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PETS: &[(&str, &str)] = &[("user", "Name two pets as a bulleted list.")];

    #[test]
    fn keeps_role_words_that_are_ordinary_text() {
        for text in [
            "Operating system: Linux",
            "Pass the user: field in the JSON body.",
            "services:\n  web:\n    user: root\n    image: nginx",
            "To set up a bot:\n1. Create an app\n2. Copy the token",
            "Google assistant: a voice service",
            "Ask the robot: yes",
            "contact super_user: now",
            "a nonassistant: role",
            "hello there",
        ] {
            assert_eq!(strip_chat_stops(text, PETS), text);
        }
    }

    #[test]
    fn strips_a_mid_line_turn_that_starts_the_answer_over() {
        for text in [
            "1. dog\n2. cat bot:\n1. fish\n2. hamster.",
            "1. dog\n2. cat bot: 1. dog\n2. cat user: Name two pets as a bulleted list.",
            "1. dog\n2. cat bot:\n1. cat\n2. fish.<|endoftext|>",
        ] {
            assert_eq!(strip_chat_stops(text, PETS), "1. dog\n2. cat");
        }
    }

    #[test]
    fn strips_a_mid_line_turn_that_repeats_a_request_message() {
        let turns = [("system", "Be brief."), ("user", "Say hello.")];
        assert_eq!(strip_chat_stops("Hi!\n user: Say hello.", &turns), "Hi!");
        assert_eq!(strip_chat_stops("Hi! system: Be brief.", &turns), "Hi!");
    }

    #[test]
    fn strips_a_role_marker_at_a_line_start_or_reply_start() {
        assert_eq!(strip_chat_stops("hello\nassistant: leaked", PETS), "hello");
        assert_eq!(strip_chat_stops("hello\nbot:", PETS), "hello");
        assert_eq!(strip_chat_stops("user: leaked", PETS), "");
        assert_eq!(strip_chat_stops(" bot: leaked", PETS), "");
    }

    #[test]
    fn strip_eos_leaves_role_words_alone() {
        assert_eq!(
            strip_eos("web:\nuser: root\n<|im_end|>"),
            "web:\nuser: root"
        );
        assert_eq!(strip_eos("hello "), "hello ");
    }

    #[test]
    fn mistrals_eos_goes_and_struck_out_text_stays() {
        assert_eq!(strip_eos("hello</s>"), "hello");
        assert_eq!(strip_eos("<s>old</s> new</s>"), "<s>old</s> new");
        for html in ["now <s>old</s>", "a </s> b"] {
            assert_eq!(strip_eos(html), html);
        }
    }

    #[test]
    fn a_thinking_block_is_no_part_of_the_answer() {
        assert_eq!(strip_thinking("[THINK]Hm.[/THINK]\nParis."), "Paris.");
        assert_eq!(strip_thinking("[THINK]Hm, the capital"), "");
        for plain in ["Paris.", " see [THINK]x[/THINK]"] {
            assert_eq!(strip_thinking(plain), plain);
        }
    }

    #[test]
    fn strips_eos_tokens() {
        assert_eq!(strip_chat_stops("hello<|endoftext|>", PETS), "hello");
        assert_eq!(strip_chat_stops("hello<|im_end|>", PETS), "hello");
        assert_eq!(strip_chat_stops("<|endoftext|>", PETS), "");
    }
}
