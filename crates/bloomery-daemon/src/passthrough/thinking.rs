//! Thinking off for the plain chats `chats_only` sends to Basalt.
//!
//! Native `/v1` answers them without thinking, and Basalt thinks unless a
//! request says otherwise. A chat with a small token limit would spend all of
//! it on thinking and come back with no text.

use std::borrow::Cow;

use serde_json::Value;

/// The fields Basalt reads a wish about thinking from.
const SAYS: [&str; 7] = [
    "enable_thinking",
    "thinking",
    "reasoning",
    "reasoning_effort",
    "reasoning_budget",
    "reasoning_budget_tokens",
    "thinking_budget_tokens",
];

/// `body` with thinking turned off, or as it came when it is no plain chat
/// or says itself what it wants.
pub(super) fn off_unless_asked(body: &str) -> Cow<'_, str> {
    let plain = serde_json::from_str::<Value>(body)
        .is_ok_and(|chat| chat.is_object() && !uses_tools(&chat) && !says(&chat));
    // Added to the text, so the rest reaches Basalt byte for byte. It goes
    // last because of two equal keys the last one counts, and a `null` one
    // may be there.
    match body.trim_end().strip_suffix('}') {
        Some(open) if plain => Cow::Owned(format!("{open},\"enable_thinking\":false}}")),
        _ => Cow::Borrowed(body),
    }
}

fn says(chat: &Value) -> bool {
    let named = |fields: &Value| SAYS.iter().any(|key| !fields[key].is_null());
    named(chat) || named(&chat["chat_template_kwargs"])
}

/// Looser than `api_v1::needs_tools`, which counts a chat that native `/v1`
/// cannot read as one without tools.
fn uses_tools(chat: &Value) -> bool {
    let filled = |list: &Value| list.as_array().is_some_and(|items| !items.is_empty());
    let chosen = |choice: &Value| !choice.is_null() && choice != "none";
    filled(&chat["tools"])
        || filled(&chat["functions"])
        || chosen(&chat["tool_choice"])
        || chosen(&chat["function_call"])
        || chat["messages"].as_array().is_some_and(|messages| {
            messages
                .iter()
                .any(|m| m["role"] == "tool" || filled(&m["tool_calls"]))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A chat with `fields` after its messages.
    fn chat(fields: &str) -> String {
        format!(r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}]{fields}}}"#)
    }

    #[test]
    fn a_plain_chat_is_sent_with_thinking_off_and_nothing_else_changed() {
        for fields in [
            "",
            r#","max_tokens":1,"stream":true"#,
            r#","tools":[],"tool_choice":"none""#,
            r#","reasoning_effort":null,"chat_template_kwargs":{"terse":true}"#,
        ] {
            let sent = off_unless_asked(&chat(fields)).into_owned();
            assert_eq!(sent, chat(&format!(r#"{fields},"enable_thinking":false"#)));
        }
        // Of two equal keys the last one counts, here and in Basalt.
        let body = chat(r#","enable_thinking":null"#) + "\n";
        let sent: Value = serde_json::from_str(&off_unless_asked(&body)).unwrap();
        assert_eq!(sent["enable_thinking"], false);
    }

    #[test]
    fn a_chat_that_uses_tools_or_says_what_it_wants_is_sent_as_it_came() {
        let call = r#"{"model":"m","messages":[{"role":"assistant","tool_calls":[{}]}]}"#;
        let result = r#"{"model":"m","messages":[{"role":"tool","content":"done"}]}"#;
        let mut bodies = vec![
            call.to_string(),
            result.to_string(),
            "[1]".into(),
            "}".into(),
        ];
        for fields in [
            // `-1` is no limit native `/v1` can read, and still a tool chat.
            r#","tools":[{"type":"function"}],"max_tokens":-1"#,
            r#","functions":[{"name":"f"}]"#,
            r#","tool_choice":"auto""#,
            r#","enable_thinking":true"#,
            r#","reasoning_effort":"high""#,
            r#","reasoning":{"effort":"low"}"#,
            r#","chat_template_kwargs":{"thinking":true}"#,
        ] {
            bodies.push(chat(fields));
        }
        for body in bodies {
            assert_eq!(off_unless_asked(&body), body);
        }
    }
}
