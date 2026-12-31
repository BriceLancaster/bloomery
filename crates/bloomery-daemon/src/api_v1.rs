//! `/v1`: an OpenAI-compatible, honest surface over the same
//! `Arc<Mutex<Pager<S>>>` `api_native` (Task 14) uses.
//!
//! "Honest" is the load-bearing word (Task 15 brief): `usage` is always the
//! real `VerifiedReply` counts, never invented; an oversized prompt gets a
//! structured `400` in the OpenAI error envelope — never silent truncation
//! (project law 2) — and every `PagerError` maps to exactly one status and
//! envelope here, same discipline as [`map_error`] in `api_native.rs`, just
//! against OpenAI's shape instead of the native one.
//!
//! **Chat templating (D4):** a chat goes out in the model's own format,
//! rendered by the engine (`Substrate::render_chat`) or from the loaded
//! model file (`Substrate::format_chat`), and the response says
//! `X-Bloomery-Template: model`. Every other request uses D4's documented
//! fallback concatenation, `"{role}: {content}\n"` per message plus a
//! trailing `"assistant:"`, and says `fallback`. A template that refuses the
//! messages is a `400`, never a quiet switch to the fallback.
//!
//! **Streaming (D3):** `stream:true` answers with server-sent events, one
//! for each piece of the reply as the model makes it, then a final chunk
//! that carries `usage`, then `data: [DONE]`. The answer starts with the
//! first piece, so a refusal before it keeps its own status. A failure after
//! it is an `error` event, and no `[DONE]` follows. What the shim cuts from a
//! reply is never sent first and missed later ([`CleanStream`]).
//!
//! **Session binding:** `X-Bloomery-Agent: <id>` must name an agent that
//! already exists (created via the native `POST /agents`, Task 14) — this
//! shim never invents its own session-id namespace on top of the pager's
//! own agent ids, so there is exactly one id space to reason about. A
//! request without the header gets an ephemeral agent at the pager's
//! configured defaults ([`Pager::default_priority`] /
//! [`Pager::default_budget_tokens`], wired from config by `main.rs`),
//! created, used once, and
//! removed via [`Pager::remove_agent`] before the response is returned —
//! Phase 1 has no session GC, so an anonymous call must never leave an
//! agent behind. If that removal itself fails (a real double-fault: the
//! error that triggered cleanup, *plus* `destroy_context` failing), the
//! response still can't carry two errors — the leak is named on stderr
//! instead of swallowed (law 4's minimum honesty).
//!
//! A header-bound agent belongs to whatever model it was created with;
//! a request naming a *different* `model` would otherwise be silently run
//! against the bound agent's real model while the response echoed back
//! the caller's string. That is exactly the kind of quiet dishonesty this
//! module exists to refuse — see `model_mismatch` in [`map_error`]'s
//! neighborhood (`chat_completions`'s own check, not a `PagerError`
//! variant, since the pager has no opinion on this — it's a shim-level
//! promise about `model` matching the id the caller gave it).

use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Map, Value};

use bloomery_substrate::contract::VerifiedReply;
use bloomery_substrate::defuse::defuse_control_tokens;
use bloomery_substrate::{ChatPrompt, ChatTurn, InferOptions, Substrate};

use crate::api_native::lock_pager;
use crate::chat_options;
use crate::chat_stops::{self, CleanStream};
use crate::http::client::{Client, Events};
use crate::pager::{Pager, PagerError};
use crate::queue::Using;
use crate::swap_gate::{self, LockFault};

/// `max_tokens` a request omits entirely. Chosen as a small, safe default
/// rather than "as many as the window allows" — an unbounded default would
/// make a client's first request to a small-context model a surprise
/// `prompt_too_large` refusal driven entirely by a field they never set.
const DEFAULT_MAX_TOKENS: u32 = 256;

/// `dispatch`'s result: a status, a JSON body, and any headers this route
/// wants set (`X-Bloomery-Template`, and `Retry-After` on a refusal that
/// waiting can cure).
pub(crate) struct V1Result {
    pub status: u16,
    pub body: Value,
    pub headers: Vec<(&'static str, String)>,
}

impl V1Result {
    fn json(status: u16, value: Value) -> Self {
        Self {
            status,
            body: value,
            headers: Vec::new(),
        }
    }
}

#[derive(serde::Deserialize)]
struct ChatMessage {
    role: String,
    /// A `Value` rather than a `String` so the two shapes OpenAI permits but
    /// this shim cannot render — `null` (which pairs with `tool_calls`) and
    /// an array of content parts (multimodal) — are *named* by
    /// [`reject_unsupported`] instead of surfacing as an opaque
    /// `invalid_json` parse failure.
    #[serde(default)]
    content: Option<Value>,
    #[serde(default)]
    tool_calls: Option<Vec<Value>>,
}

#[derive(serde::Deserialize)]
struct ChatCompletionReq {
    model: String,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    stream: Option<bool>,
    // Every field below is declared so it can be *refused*, never honored.
    // See [`reject_unsupported`].
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    functions: Option<Vec<Value>>,
    #[serde(default)]
    function_call: Option<Value>,
    /// The rest, for [`chat_options`].
    #[serde(flatten)]
    options: Map<String, Value>,
}

/// One refusal, in the envelope law 2 requires.
fn unsupported(param: &str, detail: &str) -> V1Result {
    V1Result::json(
        400,
        error_envelope(
            "invalid_request_error",
            "unsupported_parameter",
            detail.to_string(),
            Some(param),
        ),
    )
}

/// The refusals of [`reject_unsupported`] that are about tool calling.
fn refuse_tools(req: &ChatCompletionReq) -> Option<V1Result> {
    if req.tools.as_ref().is_some_and(|t| !t.is_empty()) {
        return Some(unsupported(
            "tools",
            "this endpoint does not implement tool calling; it would otherwise drop \
             `tools` and answer as though none had been sent",
        ));
    }
    if req.tool_choice.as_ref().is_some_and(|v| v != "none") {
        return Some(unsupported(
            "tool_choice",
            "this endpoint does not implement tool calling; only `\"none\"` is honest here",
        ));
    }
    if req.functions.as_ref().is_some_and(|f| !f.is_empty()) {
        return Some(unsupported(
            "functions",
            "the legacy function-calling API is not implemented",
        ));
    }
    if req.function_call.as_ref().is_some_and(|v| v != "none") {
        return Some(unsupported(
            "function_call",
            "the legacy function-calling API is not implemented",
        ));
    }
    for m in &req.messages {
        if m.role == "tool" {
            return Some(unsupported(
                "messages[].role",
                "tool-result messages cannot be rendered: this endpoint does not implement \
                 tool calling",
            ));
        }
        if m.tool_calls.as_ref().is_some_and(|c| !c.is_empty()) {
            return Some(unsupported(
                "messages[].tool_calls",
                "an assistant turn carrying tool calls cannot be rendered: this endpoint \
                 does not implement tool calling",
            ));
        }
    }
    None
}

/// Whether this shim refuses `body` for using tools, which is what
/// `[passthrough] tools_only` forwards instead.
pub(crate) fn needs_tools(body: &str) -> bool {
    serde_json::from_str::<ChatCompletionReq>(body).is_ok_and(|req| refuse_tools(&req).is_some())
}

/// Refuse any field whose meaning this shim would otherwise discard.
///
/// Found live on 2026-08-30: a hermes request carrying 37 tool definitions
/// was accepted, its `tools` array silently dropped (this struct has no
/// `deny_unknown_fields`), and answered `200` with empty content and
/// `finish_reason: "stop"` — a success envelope asserting normal completion
/// for a request whose meaning never reached the model. That is precisely
/// the silent-truncation failure the README's opening paragraph condemns.
///
/// The rule is *accept the no-op value, refuse the meaningful one*: a field
/// whose value happens to describe what bloomery already does is honest to
/// accept (an empty `tools` array asks for nothing), while any value that
/// would change the reply is refused by name rather than ignored. The options
/// that are no message and no tool are [`chat_options`]' to judge.
fn reject_unsupported(req: &ChatCompletionReq) -> Option<V1Result> {
    if let Some(refusal) = refuse_tools(req) {
        return Some(refusal);
    }

    // --- message shapes this shim cannot render.
    for m in &req.messages {
        if m.content.as_ref().and_then(Value::as_str).is_none() {
            return Some(unsupported(
                "messages[].content",
                "message content must be a string; `null` and content-part arrays are not \
                 rendered by this shim",
            ));
        }
    }
    None
}

/// Routes one `/v1` request. `segments` is the same `/`-split path
/// `http.rs` already computed for `api_native::dispatch` (e.g.
/// `/v1/chat/completions` -> `["v1", "chat", "completions"]`);
/// `agent_header` is the `X-Bloomery-Agent` header's value, if the request
/// carried one.
pub(crate) fn dispatch<S: Substrate>(
    pager: &Mutex<Pager<S>>,
    method: &str,
    segments: &[String],
    body: &str,
    agent_header: Option<&str>,
    client: &Client,
) -> V1Result {
    let parts: Vec<&str> = segments.iter().map(String::as_str).collect();
    match (method, parts.as_slice()) {
        ("GET", ["v1", "models"]) => models(pager),
        ("POST", ["v1", "chat", "completions"]) => {
            chat_completions(pager, body, agent_header, client)
        }
        _ => V1Result::json(
            404,
            error_envelope(
                "invalid_request_error",
                "not_found",
                "no such /v1 route".to_string(),
                None,
            ),
        ),
    }
}

fn lock_pager_v1<S: Substrate>(
    pager: &Mutex<Pager<S>>,
) -> Result<MutexGuard<'_, Pager<S>>, V1Result> {
    lock_pager(pager).map_err(|_| poisoned_v1())
}

/// `api_native::lock_pager`'s own body is shaped for the native API; only its
/// sticky-poison *decision* (not its JSON spelling) is reused here — `/v1`
/// still owes callers the OpenAI envelope even on a poisoned pager.
fn poisoned_v1() -> V1Result {
    V1Result::json(
        500,
        error_envelope(
            "server_error",
            "internal",
            "pager state poisoned by a prior panic; restart the daemon".to_string(),
            None,
        ),
    )
}

/// [`lock_pager_v1`] for a chat: it waits for its turn ([`crate::queue`]) and
/// for a swap to end.
fn lock_pager_for_chat<'a, S: Substrate>(
    pager: &'a Mutex<Pager<S>>,
    client: &Client,
) -> Result<Using<'a, S>, V1Result> {
    let turn = client
        .turn()
        .map_err(|refused| V1Result::json(503, refused.body(true)))?;
    let pager = swap_gate::lock_when_clear(pager).map_err(|fault| match fault {
        LockFault::Poisoned => poisoned_v1(),
        LockFault::Unavailable { message, code } => {
            V1Result::json(502, swap_gate::unavailable_body(&message, code))
        }
    })?;
    Ok(Using::new(pager, turn))
}

fn models<S: Substrate>(pager: &Mutex<Pager<S>>) -> V1Result {
    let p = match lock_pager_v1(pager) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let data: Vec<Value> = p
        .status()
        .models
        .into_iter()
        .map(|m| {
            json!({
                "id": m.name,
                "object": "model",
                "owned_by": "bloomery",
            })
        })
        .collect();
    V1Result::json(200, json!({"object": "list", "data": data}))
}

fn chat_completions<S: Substrate>(
    pager: &Mutex<Pager<S>>,
    body: &str,
    agent_header: Option<&str>,
    client: &Client,
) -> V1Result {
    let req: ChatCompletionReq = match serde_json::from_str(body) {
        Ok(r) => r,
        Err(e) => {
            return V1Result::json(
                400,
                error_envelope("invalid_request_error", "invalid_json", e.to_string(), None),
            )
        }
    };
    if let Some(refusal) = reject_unsupported(&req) {
        return refusal;
    }
    if req.messages.is_empty() {
        return V1Result::json(
            400,
            error_envelope(
                "invalid_request_error",
                "empty_messages",
                "messages must not be empty".to_string(),
                Some("messages"),
            ),
        );
    }

    let turns: Vec<ChatTurn<'_>> = req
        .messages
        .iter()
        .map(|m| ChatTurn {
            role: &m.role,
            // Guaranteed a string: `reject_unsupported` refused any other shape.
            content: m.content.as_ref().and_then(Value::as_str).unwrap_or(""),
        })
        .collect();
    let options = match chat_options::read(&req.options) {
        Ok(options) => options,
        // The boot probe measures how this daemon answers, and must not stop
        // at a field that assay adds.
        Err(refused) if client.is_probe() => {
            eprintln!(
                "bloomery-daemon: the boot probe's `{}` is not applied: {}",
                refused.param, refused.why
            );
            chat_options::read_for_probe(&req.options)
        }
        Err(refused) => return unsupported(&refused.param, &refused.why),
    };
    let max_tokens = options.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS);

    let mut p = match lock_pager_for_chat(pager, client) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    // Its turn came after the client had left: no agent is made for it, and
    // none is moved out of the way.
    if client.left().is_stopped() {
        let (status, value) = map_error(&PagerError::Stopped, None);
        return V1Result::json(status, value);
    }

    // A temperature alone passes on an engine that does not sample: clients
    // send one by habit, and the likeliest token is never a wrong answer to
    // it. The probe stays greedy, so that two boots measure the same.
    let sampling = Some(&options.sampling).filter(|_| p.samples() && !client.is_probe());
    if let (Some(param), None, false) = (options.needs_sampling, sampling, client.is_probe()) {
        return unsupported(
            param,
            "the engine behind this endpoint always takes the likeliest token and would drop it",
        );
    }

    // Design law 3 has one exception, and this is it: a grammar for a client
    // that asked for JSON. The probe never gets one.
    let grammar = match options.json.filter(|_| !client.is_probe()) {
        None => None,
        Some(json) => match p.json_grammar(&json.schema(body)) {
            Some(Ok(grammar)) => Some(grammar),
            Some(Err(why)) => return unsupported("response_format", &why),
            None => {
                return unsupported(
                    "response_format",
                    "only `{\"type\":\"text\"}` is implemented for this engine; structured \
                     output is not",
                )
            }
        },
    };

    // The next turn of a chat that is still held goes on there. The boot
    // probe always starts afresh, so that two boots measure the same.
    let own_chat = agent_header.is_none() && !client.is_probe();
    let kept = own_chat
        .then(|| resume_kept_chat(&mut p, &req.model, &turns, max_tokens))
        .flatten();
    let (kept_id, kept_prompt) = kept.unzip();

    // Ephemeral agents only: a header-named agent must already exist —
    // this shim never mints its own id namespace on top of the pager's
    // (see the module doc's "Session binding" note).
    let (agent_id, ephemeral) = match (agent_header, kept_id) {
        (Some(id), _) => (id.to_string(), false),
        (None, Some(id)) => (id, true),
        (None, None) => {
            // Read the defaults out before the `&mut` borrow the call
            // needs; they are the pager's (config-wired), never this
            // layer's own constants.
            let (priority, budget) = (p.default_priority(), p.default_budget_tokens());
            match p.create_call_agent(&req.model, priority, budget, &turns, max_tokens) {
                Ok(info) => {
                    p.take_up_anonymous_wait(&info.id, &req.model);
                    (info.id, true)
                }
                Err(e) => {
                    let (status, value) = map_error(&e, None);
                    return V1Result::json(status, value);
                }
            }
        }
    };

    // Honest refusal, not a silent-echo: a header-bound agent's model is
    // whatever it was created with, not whatever `model` the caller typed
    // this time. An ephemeral agent was just minted *from* `req.model`, so
    // this can never fire for it — only the header path can disagree.
    // `UnknownAgent` (header names an id that doesn't exist) is left to
    // `infer` below, which already reports it as `agent_not_found`.
    if !ephemeral {
        let bound_model = p
            .status()
            .agents
            .into_iter()
            .find(|a| a.id == agent_id)
            .map(|a| a.model);
        if let Some(bound_model) = bound_model {
            if bound_model != req.model {
                return V1Result::json(
                    400,
                    error_envelope(
                        "invalid_request_error",
                        "model_mismatch",
                        format!(
                            "agent {agent_id} is bound to model {bound_model}; \
                             request names {}",
                            req.model
                        ),
                        Some("model"),
                    ),
                );
            }
        }
    }

    // Protocol §11: the `/v1` chat surface never passes the task-loop
    // `</action>` stop. A templated reply ends on the model's own
    // end-of-turn token, or on the request's stop string. The fallback
    // passes the `\nuser:` boundary where the request has none, so a
    // completion cannot run on into another turn; other leaks are stripped
    // after infer; see `chat_stops`.
    let stop = (options.stop.as_deref()).unwrap_or(chat_stops::DEFAULT_CHAT_STOP);
    let mut template = Template::Fallback;
    let created = unix_now();
    let mut stream = req.stream.unwrap_or(false).then(|| ChatStream {
        client,
        id: format!("chatcmpl-{agent_id}-{created}"),
        created,
        model: &req.model,
        template,
        clean: CleanStream::of_fallback().ending_at(options.stop.as_deref()),
        events: None,
    });
    let reused = std::cell::Cell::new(None);
    let rendered = match kept_prompt {
        Some(prompt) => Ok(prompt),
        None => chat_prompt(&mut p, &agent_id, &turns),
    };
    let infer_result = rendered.and_then(|(kind, prompt)| {
        template = kind;
        let is_plain = matches!(kind, Template::Fallback);
        if let Some(stream) = stream.as_mut().filter(|_| !is_plain) {
            stream.template = kind;
            stream.clean = CleanStream::of_template().ending_at(options.stop.as_deref());
        }
        let mut opts = InferOptions::new(max_tokens)
            .with_stop(if is_plain {
                Some(stop)
            } else {
                options.stop.as_deref()
            })
            .with_stop_flag(client.left());
        opts.after_reply = prompt.after_reply.as_deref();
        // An empty answer is an answer to the boot probe.
        opts.plain_chat = is_plain && !client.is_probe();
        opts.sampling = sampling;
        opts.grammar = grammar.as_deref();
        let mut hear = stream.as_mut().map(|s| |text: &str| s.hear(text));
        opts.on_text = hear.as_mut().map(|h| h as &mut dyn FnMut(&str));
        opts.reused = Some(&reused);
        if own_chat {
            p.infer_own_chat(&agent_id, &prompt.text, opts)
        } else if client.is_probe() {
            p.infer_with(&agent_id, &prompt.text, opts)
        } else {
            p.infer_chat(&agent_id, &prompt.text, &turns, opts)
        }
    });

    // Needed only for an honest `PromptTooLarge` message's "(bound by
    // <term>)" parenthetical — looked up from the still-live agent, since
    // `PagerError::PromptTooLarge` itself doesn't carry the binding term.
    let bound_by: Option<String> = if infer_result.is_err() {
        p.status()
            .agents
            .into_iter()
            .find(|a| a.id == agent_id)
            .map(|a| a.bound_by.to_string())
    } else {
        None
    };

    if ephemeral {
        // The agent goes, but the wait its refusal promised must not.
        p.keep_anonymous_wait(&agent_id, &req.model, &infer_result);
        // Best-effort cleanup regardless of outcome: an anonymous call must
        // never leave an agent behind, whether it succeeded or was refused.
        // One that holds a chat is not left behind: it is the pager's then,
        // to use for the next turn or to drop (`pager::reuse`).
        // A failure here is a real double-fault (whatever error `infer`
        // already returned, *plus* `remove_agent`'s own `destroy_context`
        // failing) — the response can't carry two errors, so this is named
        // on stderr rather than swallowed: law 4's minimum is saying an
        // infrastructure failure, not guessing through it silently.
        let cleanup = if own_chat {
            p.finish_own_chat(&agent_id)
        } else {
            p.remove_agent(&agent_id, "ephemeral cleanup")
        };
        if let Err(cleanup_err) = cleanup {
            eprintln!(
                "bloomery-daemon: ephemeral agent {agent_id} cleanup failed: \
                 {cleanup_err:?} — agent leaked until restart"
            );
        }
    }
    drop(p);

    match infer_result {
        Ok(reply) => {
            // The engines leave the stop string in, and OpenAI does not.
            let asked = options.stop.as_deref();
            let text = asked.and_then(|stop| Some(reply.text.split_once(stop)?.0));
            let content = template.clean_reply(text.unwrap_or(&reply.text), &turns);
            let ended = text.is_some() || template.ends(&reply.text);
            let finish = finish_reason(ended, reply.completion_tokens, max_tokens);
            if let Some(stream) = stream {
                stream.finish(&content, finish, usage(&reply, reused.get()));
                return V1Result::json(200, Value::Null); // answered already
            }
            V1Result {
                status: 200,
                body: json!({
                    "id": format!("chatcmpl-{agent_id}-{created}"),
                    "object": "chat.completion",
                    "created": created,
                    "model": req.model,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": finish,
                    }],
                    "usage": usage(&reply, reused.get()),
                }),
                headers: vec![("X-Bloomery-Template", template.name().to_string())],
            }
        }
        Err(e) => {
            let (status, value) = map_error(&e, bound_by.as_deref());
            // The status is out once the stream has begun.
            if let Some(events) = stream.and_then(|s| s.events) {
                events.event(&value);
                events.finish();
            }
            let mut result = V1Result::json(status, value);
            // The residency refusal's retry hint, as the header OpenAI
            // clients already honour on a 503.
            if let PagerError::Refused {
                retry_after_ms: Some(ms),
                ..
            } = e
            {
                result
                    .headers
                    .push(("Retry-After", ms.div_ceil(1000).max(1).to_string()));
            }
            result
        }
    }
}

/// OpenAI's `finish_reason` for a reply: `"length"` when generation ran
/// all the way to `max_tokens`, `"stop"` when it ended on its own.
///
/// Every substrate stops its loop at `max_tokens`, and counts only the tokens
/// it actually generated (an end-of-generation token is never counted), so a
/// count that reached the cap is a reply the cap cut off. The one exception
/// is a stop string that landed on the very last token (`hit_stop`): that
/// reply ended on its own. `kvpress` found every cut reply labelled `"stop"`
/// (Dec 25, 2026), so a client could not tell a cut reply from a whole one.
fn finish_reason(hit_stop: bool, completion_tokens: u32, max_tokens: u32) -> &'static str {
    if !hit_stop && completion_tokens >= max_tokens {
        "length"
    } else {
        "stop"
    }
}

/// Which prompt format a request used, as `X-Bloomery-Template` names it.
#[derive(Clone, Copy)]
enum Template {
    Model,
    Fallback,
}

impl Template {
    fn name(self) -> &'static str {
        match self {
            Template::Model => "model",
            Template::Fallback => "fallback",
        }
    }

    /// Whether `raw_text` holds the string that ends a turn in this format.
    fn ends(self, raw_text: &str) -> bool {
        matches!(self, Template::Fallback) && raw_text.contains(chat_stops::DEFAULT_CHAT_STOP)
    }

    /// Drops what the format leaves around the answer: an end-of-turn token, a
    /// thinking block nobody asked for, and for the fallback also leaked turns
    /// and the space after the colon.
    fn clean_reply(self, text: &str, turns: &[ChatTurn<'_>]) -> String {
        match self {
            Template::Model => chat_stops::strip_thinking(chat_stops::strip_eos(text)).to_string(),
            Template::Fallback => {
                let pairs: Vec<_> = turns.iter().map(|t| (t.role, t.content)).collect();
                let text = text.strip_prefix(' ').unwrap_or(text);
                chat_stops::strip_chat_stops(text, &pairs)
            }
        }
    }
}

/// The kept chat that `turns` go on with, and the prompt that goes there. One
/// that cannot be rendered is left to the request's own agent to refuse.
fn resume_kept_chat<S: Substrate>(
    p: &mut Pager<S>,
    model: &str,
    turns: &[ChatTurn<'_>],
    max_tokens: u32,
) -> Option<(String, (Template, ChatPrompt))> {
    let any = p.any_kept_chat(model)?;
    let prompt = chat_prompt(p, &any, turns).ok()?;
    let id = p.take_kept_chat(model, &prompt.1.text, max_tokens)?;
    Some((id, prompt))
}

/// The prompt for `turns`: what the engine renders, else the format of the
/// loaded model, else the fallback.
///
/// The last two are written here, so their message text is defused here: the
/// substrate tokenizes control tokens in it, and a message must not be able
/// to open a turn of its own.
fn chat_prompt<S: Substrate>(
    p: &mut Pager<S>,
    agent_id: &str,
    turns: &[ChatTurn<'_>],
) -> Result<(Template, ChatPrompt), PagerError> {
    let whole = |text| ChatPrompt {
        text,
        after_reply: None,
    };
    if let Some(text) = p.render_chat(turns)? {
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
    Ok(match p.format_chat(agent_id, &turns) {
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

/// A `stream:true` answer. It begins with the first text there is.
struct ChatStream<'a> {
    client: &'a Client,
    /// The fields every chunk repeats.
    id: String,
    created: u64,
    model: &'a str,
    template: Template,
    clean: CleanStream,
    events: Option<Events>,
}

impl ChatStream<'_> {
    fn chunk(&self, delta: Value, finish: Option<&str>) -> Value {
        json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        })
    }

    /// A piece of the reply as the model made it.
    fn hear(&mut self, text: &str) {
        let piece = self.clean.push(text).to_string();
        if !piece.is_empty() {
            self.say(&piece);
        }
    }

    fn say(&mut self, content: &str) {
        let first = self.events.is_none();
        let delta = if first {
            json!({"role": "assistant", "content": content})
        } else {
            json!({"content": content})
        };
        let chunk = self.chunk(delta, None);
        self.events
            .get_or_insert_with(|| {
                self.client
                    .stream(&[("x-bloomery-template", self.template.name())])
            })
            .event(&chunk);
    }

    fn finish(mut self, content: &str, finish: &str, usage: Value) {
        let rest = self.clean.rest(content);
        // Every stream has one chunk that names the role.
        if self.events.is_none() || !rest.is_empty() {
            self.say(rest);
        }
        let mut last = self.chunk(json!({}), Some(finish));
        last["usage"] = usage;
        if let Some(events) = self.events {
            events.event(&last);
            events.line("[DONE]");
            events.finish();
        }
    }
}

/// `reused` is what the context held of the prompt already, which OpenAI
/// calls cached. It is left out when the backend did not say.
fn usage(reply: &VerifiedReply, reused: Option<u32>) -> Value {
    let mut usage = json!({
        "prompt_tokens": reply.prompt_tokens,
        "completion_tokens": reply.completion_tokens,
        "total_tokens": u64::from(reply.prompt_tokens) + u64::from(reply.completion_tokens),
    });
    if let Some(cached) = reused {
        usage["prompt_tokens_details"] = json!({ "cached_tokens": cached });
    }
    usage
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// The OpenAI-shaped error envelope every `/v1` error response uses:
/// `{"error": {"type", "code", "message", "param"?}}`.
fn error_envelope(kind: &str, code: &str, message: String, param: Option<&str>) -> Value {
    let mut error = json!({
        "type": kind,
        "code": code,
        "message": message,
    });
    if let Some(param) = param {
        error["param"] = json!(param);
    }
    json!({ "error": error })
}

/// The Task 15 brief's `/v1` error-code mapping: every [`PagerError`]
/// variant to exactly one status and OpenAI-envelope body. `bound_by`
/// (only meaningful for `PromptTooLarge`) is the agent's window-binding
/// term when the caller could still resolve it — omitted, not guessed,
/// otherwise (see the honest-refusal contract, law 2).
fn map_error(e: &PagerError, bound_by: Option<&str>) -> (u16, Value) {
    match e {
        PagerError::PromptTooLarge {
            needed_tokens,
            window_tokens,
        } => {
            let parenthetical = bound_by
                .map(|b| format!(" (bound by {b})"))
                .unwrap_or_default();
            (
                400,
                error_envelope(
                    "invalid_request_error",
                    "prompt_too_large",
                    format!(
                        "prompt needs {needed_tokens} tokens; window is {window_tokens}\
                         {parenthetical}; refusing rather than truncating"
                    ),
                    Some("messages"),
                ),
            )
        }
        PagerError::Budget {
            remaining,
            requested,
        } => (
            429,
            error_envelope(
                "insufficient_quota",
                "budget_exhausted",
                format!(
                    "agent's token budget is exhausted: {remaining} remaining, \
                     {requested} requested"
                ),
                None,
            ),
        ),
        // `/v1` never asks for a KV type, so this only appears when an
        // operator set a model's default to one the substrate cannot build.
        PagerError::KvCacheUnavailable {
            model,
            kv_cache,
            reason,
        } => (
            500,
            error_envelope(
                "server_error",
                "kv_cache_unavailable",
                format!("model {model} cannot use a {kv_cache} KV cache: {reason}"),
                Some("model"),
            ),
        ),
        PagerError::Contract(kind) => (
            500,
            error_envelope(
                "server_error",
                "contract_violation",
                format!("substrate reply omitted token stats ({kind})"),
                None,
            ),
        ),
        // Nobody is there to read this one; 499 is nginx's code for that.
        PagerError::Stopped => (
            499,
            error_envelope("invalid_request_error", "stopped", e.to_string(), None),
        ),
        // Not a 5xx, which clients send again by themselves: the engine takes
        // the likeliest token, so the same message ends the same way.
        PagerError::NoReply => (
            422,
            error_envelope("server_error", "empty_reply", e.to_string(), None),
        ),
        PagerError::ChatTemplate(reason) => (
            400,
            error_envelope(
                "invalid_request_error",
                "chat_template_rejected",
                format!("the model's chat template refused the messages: {reason}"),
                Some("messages"),
            ),
        ),
        PagerError::Grammar(reason) => (
            400,
            error_envelope(
                "invalid_request_error",
                "unsupported_parameter",
                format!("the engine cannot hold a reply to this schema: {reason}"),
                Some("response_format"),
            ),
        ),
        PagerError::Substrate(message) => (
            500,
            error_envelope("server_error", "substrate_error", message.clone(), None),
        ),
        PagerError::UnknownModel(model) => (
            404,
            error_envelope(
                "invalid_request_error",
                "model_not_found",
                format!("model '{model}' is not registered"),
                Some("model"),
            ),
        ),
        PagerError::UnknownAgent(agent) => (
            404,
            error_envelope(
                "invalid_request_error",
                "agent_not_found",
                format!("no agent with id '{agent}' (X-Bloomery-Agent)"),
                None,
            ),
        ),
        PagerError::AgentBusy { .. } => (
            409,
            error_envelope("invalid_request_error", "agent_busy", e.to_string(), None),
        ),
        // Not retried by OpenAI clients, on purpose: a silent retry would
        // succeed on an agent that has forgotten the conversation.
        PagerError::AgentMemoryLost(_) => (
            410,
            error_envelope(
                "invalid_request_error",
                "agent_memory_lost",
                e.to_string(),
                None,
            ),
        ),
        PagerError::Unprofiled(model) => (
            422,
            error_envelope(
                "invalid_request_error",
                "model_unprofiled",
                format!("model '{model}' has no capability profile"),
                Some("model"),
            ),
        ),
        PagerError::DriftBlocked { model, reference } => (
            422,
            error_envelope(
                "invalid_request_error",
                "model_drift_blocked",
                format!(
                    "model '{model}' is held out: its capability profile drifted \
                     from blessed baseline '{reference}' and the change reproduced"
                ),
                Some("model"),
            ),
        ),
        PagerError::Refused {
            needed,
            free,
            reclaimable,
            max_placeable_tokens,
            retry_after_ms,
            ..
        } => (
            503,
            error_envelope(
                "server_error",
                "residency_refused",
                format!(
                    "residency refused: needed {needed} B, free {free} B, \
                     reclaimable {reclaimable} B{advice}{retry}",
                    // An OpenAI client has no `window_cap` to re-ask with —
                    // this shim mints its agents itself — so the advice rides
                    // in the message for an operator reading the error, not
                    // as a field a caller could act on. Omitted entirely when
                    // there is none, rather than rendered as "null" prose.
                    advice = match max_placeable_tokens {
                        Some(tokens) => format!(", largest placeable window {tokens} tokens"),
                        None => String::new(),
                    },
                    retry = match retry_after_ms {
                        Some(ms) => format!("; a retry can place it in {ms} ms"),
                        None => String::new(),
                    }
                ),
                None,
            ),
        ),
    }
}
