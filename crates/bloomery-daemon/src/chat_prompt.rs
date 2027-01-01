//! From messages to the text a model reads.

use bloomery_substrate::defuse::defuse_control_tokens;
use bloomery_substrate::{ChatPrompt, ChatTurn, Substrate};

use crate::pager::{Pager, PagerError};

/// Which prompt format was used, as `X-Bloomery-Template` names it.
#[derive(Clone, Copy)]
pub(crate) enum Template {
    Model,
    Fallback,
}

/// The prompt for `turns`: what the engine renders, else the format of the
/// loaded model, else the fallback. `thinking` lets the model think before it
/// answers, where its format knows that.
///
/// The last two are written here, so their message text is defused here: the
/// substrate tokenizes control tokens in it, and a message must not be able
/// to open a turn of its own.
pub(crate) fn chat_prompt<S: Substrate>(
    p: &mut Pager<S>,
    agent_id: &str,
    turns: &[ChatTurn<'_>],
    thinking: bool,
) -> Result<(Template, ChatPrompt), PagerError> {
    let whole = |text| ChatPrompt {
        text,
        after_reply: None,
    };
    if let Some(text) = p.render_chat(turns, thinking)? {
        return Ok((Template::Model, whole(text)));
    }
    let vocab = p.chat_control_tokens(agent_id)?;
    let defuse = |text| defuse_control_tokens(text, &vocab);
    let defused: Vec<_> = turns
        .iter()
        .map(|t| (defuse(t.role), defuse(t.content)))
        .collect();
    let turns: Vec<_> = defused
        .iter()
        .map(|(role, content)| ChatTurn { role, content })
        .collect();
    Ok(match p.format_chat(agent_id, &turns, thinking) {
        Some(prompt) => (Template::Model, prompt),
        None => (Template::Fallback, whole(fallback_prompt(&turns))),
    })
}

/// D4's documented fallback template: `"{role}: {content}\n"` per message,
/// plus a trailing `"assistant:"` to prompt the completion.
///
/// No space follows that colon. English words carry their own leading space
/// as part of the token, so a prompt that already ends in one steers the
/// model away from them: Qwen4 answered English prompts in Chinese.
fn fallback_prompt(turns: &[ChatTurn<'_>]) -> String {
    let mut out = String::new();
    for t in turns {
        out.push_str(&format!("{}: {}\n", t.role, t.content));
    }
    out.push_str("assistant:");
    out
}
