//! JSON output on the real llama.cpp, with a model of noise: left to itself
//! it never writes JSON, so what is JSON here is the grammar's doing.
#![cfg(feature = "llama")]

#[path = "common/tiny_model.rs"]
mod tiny_model;

use bloomery_substrate::{
    llama::LlamaSubstrate, InferOptions, Sampling, Substrate, SubstrateError,
};
use serde_json::{json, Value};

/// One test, because the backend starts once in a process.
#[test]
fn a_reply_is_held_to_the_schema() {
    let path = tiny_model::tiny_model("json", tiny_model::Kind::Hybrid, 1);
    let mut s = LlamaSubstrate::new().unwrap();
    let m = s.load_model(&path, 0).unwrap();
    std::fs::remove_file(&path).unwrap();
    // As text, because the reply follows the order of the properties.
    let schema = r##"{
        "type": "object", "title": "Order", "additionalProperties": false,
        "properties": {
            "size": {"enum": ["small", "large"]},
            "count": {"type": "integer", "minimum": 1, "maximum": 20},
            "note": {"type": ["string", "null"], "maxLength": 6},
            "lines": {"type": "array", "items": {"$ref": "#/$defs/line"}, "minItems": 1, "maxItems": 2},
            "day": {"type": "string", "format": "date"},
            "code": {"type": "string", "pattern": "^[A-C]{2}-[0-9]$"}
        },
        "required": ["size", "count", "note", "lines", "day", "code"],
        "$defs": {"line": {"anyOf": [{"type": "boolean"}, {"const": "none"}]}}
    }"##;
    let grammar = s.json_grammar(schema).unwrap().unwrap();
    let ask = |s: &mut LlamaSubstrate, grammar: Option<&str>, seed: Option<i64>| {
        let c = s.create_context(m, 1024).unwrap();
        let sampling = seed.map(|seed| Sampling {
            temperature: 1.0,
            seed: Some(seed),
            ..Sampling::default()
        });
        let mut opts = InferOptions::new(400);
        opts.sampling = sampling.as_ref();
        opts.grammar = grammar;
        let reply = s.infer_with(c, "An order, please.", opts);
        s.destroy_context(c).unwrap();
        reply
    };

    let mut replies = Vec::new();
    for seed in [None, Some(1), Some(2), Some(3), Some(4), Some(5)] {
        let free = ask(&mut s, None, seed).unwrap().text;
        assert!(serde_json::from_str::<Value>(&free).is_err(), "{free}");

        let reply = ask(&mut s, Some(&grammar), seed).unwrap();
        assert!(reply.completion_tokens.unwrap() < 400, "{}", reply.text);
        let order: Value = serde_json::from_str(&reply.text)
            .unwrap_or_else(|e| panic!("seed {seed:?}: {e}: {}", reply.text));
        assert!(["small", "large"].iter().any(|size| order["size"] == *size));
        assert!((1..=20).contains(&order["count"].as_i64().unwrap()));
        let note = &order["note"];
        let short = |note: &str| note.chars().count() <= 6;
        assert!(note.as_str().is_none_or(short), "{note:?}");
        assert!((1..=2).contains(&order["lines"].as_array().unwrap().len()));
        assert_eq!(order["day"].as_str().unwrap().len(), 10);
        assert_eq!(order["code"].as_str().unwrap().len(), 4);
        let at = |name: &str| reply.text.find(&format!("\"{name}\"")).unwrap();
        assert!(
            at("size") < at("count") && at("day") < at("code"),
            "{}",
            reply.text
        );
        assert_eq!(ask(&mut s, Some(&grammar), seed).unwrap().text, reply.text);
        replies.push(reply.text);
    }
    replies.sort();
    replies.dedup();
    assert!(replies.len() > 3, "the draws still count: {replies:?}");

    // `json_object`: any object at all, which may be long.
    let any = s.json_grammar(r#"{"type":"object"}"#).unwrap().unwrap();
    assert!(ask(&mut s, Some(&any), Some(1))
        .unwrap()
        .text
        .starts_with('{'));

    // As deep as a schema may be, on the small stack of a test's thread.
    let pattern = format!("^{}a$", "b?".repeat(490));
    let pattern = json!({"type": "string", "pattern": pattern});
    let defs = (0..490).map(|i| {
        let to = json!({"$ref": format!("#/$defs/d{}", i + 1)});
        (format!("d{i}"), to)
    });
    let mut defs = serde_json::Map::from_iter(defs);
    defs.insert("d490".to_string(), pattern);
    let deep = json!({"$ref": "#/$defs/d0", "$defs": defs}).to_string();
    let deep = s.json_grammar(&deep).unwrap().unwrap();
    let reply = ask(&mut s, Some(&deep), None).unwrap().text;
    assert!(reply.starts_with('"') && reply.ends_with("a\""), "{reply}");

    // A grammar the engine cannot use leaves the context as it was.
    let c = s.create_context(m, 256).unwrap();
    s.infer(c, "Hello", 4, None).unwrap();
    let held = s.context_tokens(c).unwrap();
    let far = json!({"type": "array", "items": {"type": "null"}, "minItems": 5000});
    let far = s.json_grammar(&far.to_string()).unwrap().unwrap();
    for bad in [far.as_str(), "root ::= root", "nonsense"] {
        let mut opts = InferOptions::new(4);
        opts.grammar = Some(bad);
        let refused = s.infer_with(c, "Hello", opts);
        assert!(
            matches!(refused, Err(SubstrateError::Grammar(_))),
            "{refused:?}"
        );
    }
    assert_eq!(s.context_tokens(c).unwrap(), held);
    s.infer(c, "Hello", 4, None).unwrap();
}
