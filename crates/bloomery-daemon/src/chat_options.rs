//! The options of a `/v1` chat: which are applied, which change nothing here
//! and pass, and which are refused.
//!
//! A value passes when it says what this daemon does anyway, or when it has
//! no say in the reply. Any other one that would be dropped is refused by
//! name, a field nobody here knows included: a `200` would claim that it was
//! applied.

use bloomery_substrate::Sampling;
use serde_json::{Map, Value};

/// An option this chat cannot be given.
#[derive(Debug, PartialEq)]
pub(crate) struct Refused {
    pub(crate) param: String,
    pub(crate) why: String,
}

fn refused(param: &str, why: &str) -> Refused {
    Refused {
        param: param.to_string(),
        why: why.to_string(),
    }
}

/// The options that are applied.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct ChatOptions {
    pub(crate) max_tokens: Option<u32>,
    /// Where the reply ends. It is no part of the reply.
    pub(crate) stop: Option<String>,
    pub(crate) sampling: Sampling,
    /// The first option in `sampling` that a greedy engine does not apply.
    pub(crate) needs_sampling: Option<&'static str>,
}

/// Fields with no say in the reply: they are about the caller, about billing
/// and caching at OpenAI, or a hint. `usage` is always sent, whatever
/// `stream_options` says, and only a tool call could be parallel.
const HARMLESS: &[&str] = &[
    "cache_prompt",
    "metadata",
    "parallel_tool_calls",
    "prediction",
    "prompt_cache_key",
    "prompt_cache_retention",
    "safety_identifier",
    "service_tier",
    "store",
    "stream_options",
    "user",
];

/// Reads every field of a request that is not one of its messages or tools.
/// `null` is a field left out.
pub(crate) fn read(fields: &Map<String, Value>) -> Result<ChatOptions, Refused> {
    let mut options = ChatOptions::default();
    let sampling = &mut options.sampling;
    let mut needs = None;
    let number = |name: &'static str, value: &Value, ok: fn(f64) -> bool, expected: &str| {
        value
            .as_f64()
            .filter(|n| ok(*n))
            .ok_or_else(|| refused(name, &format!("expected {expected}")))
    };
    for (name, value) in fields.iter().filter(|(_, value)| !value.is_null()) {
        match name.as_str() {
            "max_tokens" | "max_completion_tokens" => {
                let tokens = value.as_u64().and_then(|n| u32::try_from(n).ok());
                let Some(tokens) = tokens else {
                    return Err(refused(name, "expected a whole number of tokens"));
                };
                if options.max_tokens.is_some_and(|other| other != tokens) {
                    return Err(refused(
                        "max_completion_tokens",
                        "`max_tokens` is its older name, and the two differ",
                    ));
                }
                options.max_tokens = Some(tokens);
            }
            "stop" => options.stop = stop(value)?,
            "temperature" => {
                sampling.temperature =
                    number("temperature", value, |n| n >= 0.0, "a number of at least 0")?;
            }
            "top_p" => {
                let n = number(
                    "top_p",
                    value,
                    |n| n > 0.0 && n <= 1.0,
                    "a number above 0 and up to 1",
                )?;
                sampling.top_p = needed(&mut needs, "top_p", n, 1.0);
            }
            "min_p" => {
                let n = number(
                    "min_p",
                    value,
                    |n| (0.0..=1.0).contains(&n),
                    "a number from 0 to 1",
                )?;
                sampling.min_p = needed(&mut needs, "min_p", n, 0.0);
            }
            "presence_penalty" => {
                let n = number("presence_penalty", value, f64::is_finite, "a number")?;
                sampling.presence_penalty = needed(&mut needs, "presence_penalty", n, 0.0);
            }
            "frequency_penalty" => {
                let n = number("frequency_penalty", value, f64::is_finite, "a number")?;
                sampling.frequency_penalty = needed(&mut needs, "frequency_penalty", n, 0.0);
            }
            "repetition_penalty" => {
                let n = number("repetition_penalty", value, |n| n > 0.0, "a number above 0")?;
                sampling.repetition_penalty = needed(&mut needs, "repetition_penalty", n, 1.0);
            }
            "top_k" => match value.as_i64() {
                Some(-1 | 0) => {}
                Some(k) if k > 0 => {
                    sampling.top_k = Some(k);
                    needs.get_or_insert("top_k");
                }
                _ => return Err(refused("top_k", "expected a whole number of at least -1")),
            },
            // Without sampling a reply is the same with every seed.
            "seed" => match value.as_i64() {
                Some(seed) => sampling.seed = Some(seed),
                None => return Err(refused("seed", "expected a whole number")),
            },
            name if HARMLESS.contains(&name) => {}
            name => fixed(name, value)?,
        }
    }
    options.needs_sampling = needs;
    Ok(options)
}

/// The same for the boot probe, which is answered whatever it sends: only
/// the length and the stop string count, where they can be read.
pub(crate) fn read_for_probe(fields: &Map<String, Value>) -> ChatOptions {
    let known = ["max_tokens", "max_completion_tokens", "stop"];
    let each = fields
        .iter()
        .filter(|(name, _)| known.contains(&name.as_str()))
        .filter_map(|(name, value)| read(&Map::from_iter([(name.clone(), value.clone())])).ok());
    each.fold(ChatOptions::default(), |options, one| ChatOptions {
        max_tokens: options.max_tokens.or(one.max_tokens),
        stop: options.stop.or(one.stop),
        ..options
    })
}

/// `value`, unless it is the one that switches its option off.
fn needed(
    needs: &mut Option<&'static str>,
    name: &'static str,
    value: f64,
    off: f64,
) -> Option<f64> {
    (value != off).then(|| {
        needs.get_or_insert(name);
        value
    })
}

fn stop(value: &Value) -> Result<Option<String>, Refused> {
    let one = match value {
        Value::Array(stops) => match stops.as_slice() {
            [] => return Ok(None),
            [one] => one,
            _ => {
                return Err(refused(
                    "stop",
                    "the engine watches for one stop string, not several",
                ))
            }
        },
        one => one,
    };
    match one.as_str() {
        Some(text) if !text.is_empty() => Ok(Some(text.to_string())),
        _ => Err(refused("stop", "expected a string that is not empty")),
    }
}

/// The options with one value here.
fn fixed(name: &str, value: &Value) -> Result<(), Refused> {
    let (same, why) = match name {
        "n" => (
            value.as_f64() == Some(1.0),
            "this endpoint returns exactly one choice; only `1` is honest here",
        ),
        "logprobs" => (value == &Value::Bool(false), "logprobs are not implemented"),
        "top_logprobs" => (value.as_f64() == Some(0.0), "logprobs are not implemented"),
        "logit_bias" => (
            value.as_object().is_some_and(Map::is_empty),
            "token biases are not implemented",
        ),
        "response_format" => (
            value["type"] == "text",
            "only `{\"type\":\"text\"}` is implemented; structured output is not",
        ),
        "modalities" => (
            value
                .as_array()
                .is_some_and(|m| m.iter().all(|m| m == "text")),
            "a reply is always text",
        ),
        "verbosity" => (value == "medium", "how much a reply says cannot be set"),
        // A reply that thinks spends `max_tokens` before its answer starts.
        "reasoning_effort" => (value == "none", NO_THINKING),
        "enable_thinking" => (value == &Value::Bool(false), NO_THINKING),
        "thinking" => (value["type"] == "disabled", NO_THINKING),
        "chat_template_kwargs" => (
            value.as_object().is_some_and(|kwargs| {
                kwargs
                    .iter()
                    .all(|(k, v)| k == "enable_thinking" && v == false)
            }),
            "nothing is passed on to the chat template, and thinking is off",
        ),
        _ => (
            false,
            "this endpoint does not know the field and would drop it",
        ),
    };
    if same {
        Ok(())
    } else {
        Err(refused(name, why))
    }
}

const NO_THINKING: &str = "models answer without thinking here";

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn read_one(fields: Value) -> Result<ChatOptions, Refused> {
        read(fields.as_object().unwrap())
    }

    #[test]
    fn what_changes_nothing_passes() {
        for fields in [
            json!({"n": 1, "logprobs": false, "top_logprobs": 0, "logit_bias": {}}),
            json!({"top_p": 1, "min_p": 0, "top_k": 0, "seed": 7}),
            json!({"presence_penalty": 0, "frequency_penalty": 0.0, "repetition_penalty": 1}),
            json!({"stop": [], "response_format": {"type": "text"}, "modalities": ["text"]}),
            json!({"reasoning_effort": "none", "enable_thinking": false}),
            json!({"thinking": {"type": "disabled"}, "verbosity": "medium"}),
            json!({"chat_template_kwargs": {"enable_thinking": false}}),
            json!({"user": "u", "metadata": {"a": "b"}, "store": true, "service_tier": "auto"}),
            json!({"stream_options": {"include_usage": true}, "parallel_tool_calls": true}),
            json!({"response_format": null, "stop": null, "whatever": null}),
        ] {
            let options = read_one(fields.clone()).unwrap_or_else(|e| panic!("{fields}: {e:?}"));
            assert_eq!(options.needs_sampling, None, "{fields}");
        }
    }

    #[test]
    fn what_would_be_dropped_is_refused_by_name() {
        for (name, value) in [
            ("n", json!(2)),
            ("logprobs", json!(true)),
            ("top_logprobs", json!(3)),
            ("logit_bias", json!({"50256": -100})),
            ("response_format", json!({"type": "json_object"})),
            ("modalities", json!(["text", "audio"])),
            ("verbosity", json!("low")),
            ("reasoning_effort", json!("high")),
            ("enable_thinking", json!(true)),
            ("thinking", json!({"type": "enabled"})),
            ("chat_template_kwargs", json!({"custom": 1})),
            ("stop", json!(["a", "b"])),
            ("stop", json!("")),
            ("stop", json!(3)),
            ("temperature", json!(-0.1)),
            ("temperature", json!("hot")),
            ("top_p", json!(0)),
            ("min_p", json!(1.5)),
            ("top_k", json!(-2)),
            ("top_k", json!(1.5)),
            ("seed", json!("x")),
            ("repetition_penalty", json!(0)),
            ("presence_penalty", json!("x")),
            ("frequency_penalty", json!([])),
            ("max_completion_tokens", json!(-1)),
            ("mirostat", json!(2)),
        ] {
            let refused = read_one(json!({ name: value })).expect_err(name);
            assert_eq!(refused.param, name);
        }
    }

    #[test]
    fn what_the_engine_can_do_is_passed_on() {
        let options = read_one(json!({
            "max_completion_tokens": 9, "max_tokens": 9, "stop": ["END"], "temperature": 0.7,
            "top_p": 0.9, "top_k": 20, "min_p": 0.1, "seed": 5, "presence_penalty": 0.5,
            "frequency_penalty": -0.5, "repetition_penalty": 1.1,
        }))
        .unwrap();
        assert_eq!(options.max_tokens, Some(9));
        assert_eq!(options.stop.as_deref(), Some("END"));
        assert!(options.needs_sampling.is_some());
        assert_eq!(
            options.sampling,
            Sampling {
                temperature: 0.7,
                top_p: Some(0.9),
                top_k: Some(20),
                min_p: Some(0.1),
                seed: Some(5),
                presence_penalty: Some(0.5),
                frequency_penalty: Some(-0.5),
                repetition_penalty: Some(1.1),
            }
        );
        let differ = read_one(json!({"max_completion_tokens": 9, "max_tokens": 8}));
        assert_eq!(differ.unwrap_err().param, "max_completion_tokens");
    }
}
