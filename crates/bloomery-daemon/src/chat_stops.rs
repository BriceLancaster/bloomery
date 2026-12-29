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

const MISTRAL_EOS: &str = "</s>";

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
    match text.strip_suffix(MISTRAL_EOS) {
        Some(body) if text.matches(MISTRAL_EOS).count() > text.matches("<s>").count() => {
            body.trim_end()
        }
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

/// Gives a reply out while it is still being made, without what cleaning the
/// whole of it will take away.
///
/// It holds back what a later piece can still make part of that: the start
/// of a token that would end the reply, and the space before it.
pub struct CleanStream {
    raw: String,
    /// What the reply may be cut at. The token of [`MISTRAL_EOS`] counts
    /// only at its end.
    cuts: Vec<String>,
    /// Where the answer starts in `raw`, once that is known.
    start: Option<usize>,
    /// How far into `raw` the parts given go.
    given: usize,
    cut: bool,
    is_fallback: bool,
}

impl CleanStream {
    /// For a reply that [`strip_eos`] cleans.
    pub fn of_text() -> Self {
        CleanStream {
            raw: String::new(),
            cuts: CHAT_EOS_TOKENS.iter().map(|t| t.to_string()).collect(),
            start: Some(0),
            given: 0,
            cut: false,
            is_fallback: false,
        }
    }

    /// For a reply that [`strip_thinking`] cleans too.
    pub fn of_template() -> Self {
        CleanStream {
            start: None,
            ..Self::of_text()
        }
    }

    /// For a reply that [`strip_chat_stops`] cleans, after one space before
    /// it is dropped. From the first word that could open a turn nothing is
    /// given out: only the whole reply shows what it is.
    pub fn of_fallback() -> Self {
        let mut stream = Self::of_text();
        let markers = CHAT_ROLES.iter().map(|role| format!("{role}:"));
        stream.cuts.extend(markers);
        stream.start = None;
        stream.is_fallback = true;
        stream
    }

    /// Ends at `stop` too, which is cut off with what follows it.
    pub fn ending_at(mut self, stop: Option<&str>) -> Self {
        self.cuts.extend(stop.map(str::to_string));
        self
    }

    /// Takes the next piece, and returns what is certain by now and was not
    /// given yet.
    pub fn push(&mut self, piece: &str) -> &str {
        self.raw.push_str(piece);
        if self.start.is_none() {
            self.start = if self.is_fallback {
                (!self.raw.is_empty()).then(|| usize::from(self.raw.starts_with(' ')))
            } else {
                answer_start(&self.raw)
            };
            self.given = self.start.unwrap_or(0);
        }
        if self.start.is_none() || self.cut {
            return "";
        }
        let new = &self.raw[self.given..];
        let cut = self.cuts.iter().filter_map(|t| new.find(t.as_str())).min();
        self.cut = cut.is_some();
        let certain = match cut {
            Some(end) => &new[..end],
            None => new.strip_suffix(MISTRAL_EOS).unwrap_or_else(|| {
                let started = |token: &str| {
                    (1..token.len())
                        .rev()
                        .find(|&n| new.ends_with(&token[..n]))
                        .unwrap_or(0)
                };
                let tokens = self.cuts.iter().map(String::as_str).chain([MISTRAL_EOS]);
                &new[..new.len() - tokens.map(started).max().unwrap_or(0)]
            }),
        };
        let from = self.given;
        self.given += certain.trim_end().len();
        &self.raw[from..self.given]
    }

    /// What is left of `whole`, the finished reply after cleaning.
    pub fn rest<'t>(&self, whole: &'t str) -> &'t str {
        let given = self.given - self.start.unwrap_or(self.given);
        whole.get(given..).unwrap_or_default()
    }
}

/// Where [`strip_thinking`] lets the answer in `raw` start, or `None` while
/// more of it can change that.
fn answer_start(raw: &str) -> Option<usize> {
    let text = raw.trim_start();
    let Some(block) = text.strip_prefix("[THINK]") else {
        return (!"[THINK]".starts_with(text)).then_some(0);
    };
    let (thinking, answer) = block.split_once("[/THINK]")?;
    if CHAT_EOS_TOKENS.iter().any(|t| thinking.contains(t)) {
        return None;
    }
    let answer = answer.trim_start();
    (!answer.is_empty()).then(|| raw.len() - answer.len())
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
    fn a_reply_is_cleaned_the_same_in_pieces_and_whole() {
        for text in [
            "",
            " ",
            "Paris.",
            "  Paris is big.  ",
            "Paris. <|im_end|>\n<|im_start|>user",
            "a <| b <|im_ c <|endoftext|>",
            "a < b </ c </s",
            "Paris. </s>",
            "Paris.</s></s>",
            "<s>old</s> new </s>",
            "now <s>old</s>",
            "a </s> b",
            "[THINK]Hm.[/THINK]\n\n Paris. <|im_end|>",
            "[THINK]Hm.[/THINK]  ",
            "[THINK]Hm <|im_end|>",
            "[THINK]Hm <|im_end|>[/THINK] x",
            " [THI",
            "[THINKING] is a word",
            " Paris.\nuser: more",
            "Paris. bot: Paris.",
            "The bot: a story. The user: another",
            "abuse of a robot",
            "h\u{e9}t\u{e9} \u{1f600}<|im_end|>",
        ] {
            let mut cuts: Vec<usize> = (0..=text.len()).collect();
            cuts.retain(|&i| text.is_char_boundary(i));
            let joined = |mut clean: CleanStream, pieces: &[&str], whole: &str| {
                let mut out = String::new();
                for piece in pieces {
                    out.push_str(clean.push(piece));
                }
                assert_eq!(out + clean.rest(whole), whole, "{pieces:?}");
            };
            let one_by_one: Vec<&str> = cuts.windows(2).map(|w| &text[w[0]..w[1]]).collect();
            let mut splits = vec![one_by_one];
            for &a in &cuts {
                for &b in cuts.iter().filter(|&&b| b >= a) {
                    splits.push(vec![&text[..a], &text[a..b], &text[b..]]);
                }
            }
            let fallback = strip_chat_stops(text.strip_prefix(' ').unwrap_or(text), PETS);
            for pieces in &splits {
                joined(CleanStream::of_text(), pieces, strip_eos(text));
                let answer = strip_thinking(strip_eos(text));
                joined(CleanStream::of_template(), pieces, answer);
                joined(CleanStream::of_fallback(), pieces, &fallback);
            }
        }
    }

    #[test]
    fn a_piece_waits_only_while_it_may_be_taken_away() {
        let mut clean = CleanStream::of_template();
        assert_eq!(clean.push("Paris"), "Paris");
        assert_eq!(clean.push(" is"), " is");
        assert_eq!(clean.push(" <"), "");
        assert_eq!(clean.push("b> "), " <b>");
        assert_eq!(clean.push("<|im_end|>"), "");
        assert_eq!(clean.rest("Paris is <b>"), "");
    }

    #[test]
    fn strips_eos_tokens() {
        assert_eq!(strip_chat_stops("hello<|endoftext|>", PETS), "hello");
        assert_eq!(strip_chat_stops("hello<|im_end|>", PETS), "hello");
        assert_eq!(strip_chat_stops("<|endoftext|>", PETS), "");
    }
}
