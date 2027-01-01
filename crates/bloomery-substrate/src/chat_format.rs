//! What llama.cpp's own template engine leaves to its caller: how a chat goes
//! on after a reply, and a prompt that asks for no thinking.
#![cfg_attr(not(feature = "llama"), allow(dead_code))]

use crate::ChatTurn;

/// Stands for the reply a context already holds.
const REPLY: &str = "@@the reply so far@@";

/// An answer that skips the thinking, as Qwen's templates open one.
pub(crate) const NO_THINKING: &str = "<think>\n\n</think>\n\n";

/// An answer that starts with the thinking, as Qwen's own replies do.
pub(crate) const THINKING: &str = "<think>\n";

/// The two control tokens that make up ChatML.
pub(crate) const CHATML: [&str; 2] = ["<|im_start|>", "<|im_end|>"];

/// What `render` puts after a reply for `turns` to follow: the end of that
/// reply in the model's own format, then the turns. `None` if the format
/// rewrites replies.
pub(crate) fn after_reply(
    turns: &[ChatTurn<'_>],
    render: impl Fn(&[ChatTurn<'_>]) -> Option<String>,
) -> Option<String> {
    let turn = |role, content| ChatTurn { role, content };
    let mut chat = vec![turn("user", "hi"), turn("assistant", REPLY)];
    chat.extend_from_slice(turns);
    render(&chat)?
        .split_once(REPLY)
        .map(|(_, rest)| rest.to_string())
}

/// Whether `template`, a Jinja source, opens an answer with [`NO_THINKING`]
/// when it is told not to think. llama.cpp cannot tell it.
pub(crate) fn can_skip_thinking(template: &str) -> bool {
    let escaped = NO_THINKING.replace('\n', "\\n");
    template.contains("enable_thinking")
        && (template.contains(&escaped) || template.contains(NO_THINKING))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chatml(turns: &[ChatTurn<'_>]) -> Option<String> {
        let turn = |t: &ChatTurn<'_>| format!("<|im_start|>{}\n{}<|im_end|>\n", t.role, t.content);
        Some(turns.iter().map(turn).collect::<String>() + "<|im_start|>assistant\n")
    }

    #[test]
    fn a_chat_goes_on_with_the_end_of_the_reply() {
        let turns = [ChatTurn {
            role: "user",
            content: "and @@the reply so far@@?",
        }];
        assert_eq!(
            after_reply(&turns, chatml).unwrap(),
            "<|im_end|>\n<|im_start|>user\nand @@the reply so far@@?<|im_end|>\n\
             <|im_start|>assistant\n"
        );
        let drops_replies = |_: &[ChatTurn<'_>]| Some("user: hi".to_string());
        assert_eq!(after_reply(&turns, drops_replies), None);
        assert_eq!(after_reply(&turns, |_: &[ChatTurn<'_>]| None), None);
    }

    #[test]
    fn only_a_template_that_can_skip_thinking_is_told_to() {
        let qwen = r"{%- if enable_thinking is defined and enable_thinking is false %}
            {{- '<think>\n\n</think>\n\n' }}{%- endif %}";
        assert!(can_skip_thinking(qwen));
        assert!(can_skip_thinking(&qwen.replace("\\n", "\n")));
        for other in [
            r"{{ '<|im_start|>assistant\n' }}",
            r"{%- if enable_thinking %}{{ '<think>\n' }}{%- endif %}",
            r"{{ '<think>\n\n</think>\n\n' + content }}",
        ] {
            assert!(!can_skip_thinking(other), "{other}");
        }
    }
}
