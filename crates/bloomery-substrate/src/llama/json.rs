//! From a JSON schema to the grammar that holds a reply to it.
//!
//! llama.cpp has a converter for this, and it passes over what it cannot
//! express: a `minimum` on a number, `uniqueItems`, a string format it has no
//! rule for. A client would believe that it was applied, so the schema is read
//! here first, in the converter's own order, and such a keyword is refused.

use std::collections::HashSet;

use llama_cpp_2::json_schema_to_grammar;
use serde_json::{Map, Value};

/// A larger schema is refused.
const MAX_BYTES: usize = 64 * 1024;
/// And one with more schemas in it. The converter's work grows with the
/// square of an object's optional properties.
const MAX_NODES: usize = 500;
/// And one with a longer pattern in it. llama.cpp calls itself for every part
/// that may be left out, on the thread of the request.
const MAX_PATTERN: usize = 1000;
/// The converter also calls itself for every level of a schema, for every `$ref` and,
/// inside its regular expressions, for every letter. That must not depend on
/// how much stack a request's thread has.
const STACK_BYTES: usize = 64 * 1024 * 1024;

/// Keywords that say something about a schema and nothing about the reply.
const NOTES: &[&str] = &[
    "$comment",
    "$defs",
    "$id",
    "$schema",
    "default",
    "definitions",
    "deprecated",
    "description",
    "discriminator",
    "examples",
    "readOnly",
    "title",
    "writeOnly",
];

/// The formats the converter has a rule for.
const FORMATS: &[&str] = &["date", "time", "date-time", "uuid"];

/// The grammar for `schema`, or why there is none.
pub(super) fn grammar_for(schema: &str) -> Result<String, String> {
    if schema.len() > MAX_BYTES {
        return Err(format!("the schema is larger than {MAX_BYTES} bytes"));
    }
    let root: Value = serde_json::from_str(schema).map_err(|e| format!("the schema: {e}"))?;
    let mut check = Check {
        root: &root,
        refs: HashSet::new(),
        patterns: Vec::new(),
        nodes: 0,
    };
    check.node(&root, "#")?;
    let patterns = std::mem::take(&mut check.patterns);
    std::thread::scope(|scope| {
        let convert = || {
            for (path, pattern) in patterns {
                let alone = serde_json::json!({"type": "string", "pattern": pattern});
                // The converter's answer to a pattern it cannot express.
                let gave_up =
                    |grammar: String| grammar.lines().any(|line| line == "root ::= string");
                if json_schema_to_grammar(&alone.to_string()).map_or(true, gave_up) {
                    return Err(not_held(path, "pattern"));
                }
            }
            json_schema_to_grammar(schema).map_err(|e| format!("the schema: {e}"))
        };
        std::thread::Builder::new()
            .stack_size(STACK_BYTES)
            .spawn_scoped(scope, convert)
            .map_err(|e| format!("no thread for the schema: {e}"))?
            .join()
            .unwrap_or_else(|_| Err("the schema could not be converted".to_string()))
    })
}

fn not_held(path: impl std::fmt::Display, keyword: &str) -> String {
    format!("`{keyword}` at {path}: a reply cannot be held to it here")
}

struct Check<'a> {
    root: &'a Value,
    /// The references followed so far. One may lead back to itself.
    refs: HashSet<&'a str>,
    patterns: Vec<(String, &'a str)>,
    nodes: usize,
}

impl<'a> Check<'a> {
    fn node(&mut self, schema: &'a Value, path: &str) -> Result<(), String> {
        self.nodes += 1;
        if self.nodes > MAX_NODES {
            return Err(format!("more than {MAX_NODES} schemas in one"));
        }
        let Some(fields) = schema.as_object() else {
            return Err(format!("{path} is not a schema object"));
        };
        let applied = self.applied(fields, path)?;
        let dropped = |name: &&String| {
            let name = name.as_str();
            !NOTES.contains(&name) && !applied.contains(&name)
        };
        match fields.keys().find(dropped) {
            Some(name) => Err(not_held(path, name)),
            None => Ok(()),
        }
    }

    /// The keywords of `fields` that the converter applies.
    fn applied(
        &mut self,
        fields: &'a Map<String, Value>,
        path: &str,
    ) -> Result<Vec<&'static str>, String> {
        if let Some(to) = fields.get("$ref") {
            self.follow(to, path)?;
            return Ok(vec!["$ref"]);
        }
        // `oneOf` counts as `anyOf`: that only one of them fits is the
        // schema's to see to.
        for key in ["oneOf", "anyOf"] {
            if let Some(each) = fields.get(key) {
                self.each(each, &format!("{path}/{key}"))?;
                return Ok(vec![key]);
            }
        }
        // An `allOf` is converted as if it were made of objects, with every
        // property required.
        if fields.contains_key("allOf") {
            return Err(not_held(path, "allOf"));
        }
        if fields.contains_key("const") {
            return Ok(vec!["type", "const"]);
        }
        if let Some(values) = fields.get("enum") {
            if values.as_array().is_none_or(Vec::is_empty) {
                return Err(not_held(path, "enum"));
            }
            return Ok(vec!["type", "enum"]);
        }
        match fields.get("type") {
            None => self.of_type(self.guessed_type(fields), fields, path),
            Some(Value::String(name)) => self.of_type(name, fields, path),
            Some(Value::Array(names)) => {
                let mut applied = Vec::new();
                let mut seen = HashSet::new();
                for name in names {
                    let name = name.as_str().filter(|name| seen.insert(*name));
                    let name = name.ok_or_else(|| not_held(path, "type"))?;
                    applied.extend(self.of_type(name, fields, path)?);
                }
                Ok(applied)
            }
            Some(_) => Err(not_held(path, "type")),
        }
    }

    /// Without a type, the first of these keywords decides.
    fn guessed_type(&self, fields: &Map<String, Value>) -> &'static str {
        let has = |names: &[&str]| names.iter().any(|name| fields.contains_key(*name));
        if has(&["properties"])
            || fields
                .get("additionalProperties")
                .is_some_and(|v| v != true)
        {
            "object"
        } else if has(&["items", "prefixItems"]) {
            "array"
        } else if has(&["pattern", "minLength", "maxLength", "format"]) {
            "string"
        } else {
            "anything"
        }
    }

    fn of_type(
        &mut self,
        name: &str,
        fields: &'a Map<String, Value>,
        path: &str,
    ) -> Result<Vec<&'static str>, String> {
        let keywords: &[&str] = match name {
            "object" => {
                self.object(fields, path)?;
                &["type", "properties", "required", "additionalProperties"]
            }
            "array" => {
                self.array(fields, path)?;
                &["type", "items", "prefixItems", "minItems", "maxItems"]
            }
            "string" => {
                self.string(fields, path)?;
                &["type", "pattern", "format", "minLength", "maxLength"]
            }
            "integer" => {
                integer(fields, path)?;
                &[
                    "type",
                    "minimum",
                    "exclusiveMinimum",
                    "maximum",
                    "exclusiveMaximum",
                ]
            }
            "number" | "boolean" | "null" => &["type"],
            "anything" if !fields.contains_key("type") => &[],
            _ => return Err(not_held(path, "type")),
        };
        Ok(keywords.to_vec())
    }

    fn follow(&mut self, to: &'a Value, path: &str) -> Result<(), String> {
        let to = to.as_str().filter(|to| to.starts_with("#/"));
        let to = to.ok_or_else(|| not_held(path, "$ref"))?;
        if !self.refs.insert(to) {
            return Ok(());
        }
        // No `~1` or `%20`: the converter takes each part as it stands.
        let step = |at: &'a Value, part: &str| match at {
            Value::Array(items) => items.get(part.parse::<usize>().ok()?),
            at => at.get(part),
        };
        let target = to[2..].split('/').try_fold(self.root, step);
        let target = target.ok_or_else(|| format!("{path} refers to {to}, which is not there"))?;
        self.node(target, to)
    }

    fn each(&mut self, schemas: &'a Value, path: &str) -> Result<(), String> {
        let list = schemas.as_array().filter(|list| !list.is_empty());
        let list = list.ok_or_else(|| format!("{path} is not a list of schemas"))?;
        for (i, schema) in list.iter().enumerate() {
            self.node(schema, &format!("{path}/{i}"))?;
        }
        Ok(())
    }

    fn object(&mut self, fields: &'a Map<String, Value>, path: &str) -> Result<(), String> {
        let properties = match fields.get("properties") {
            Some(Value::Object(properties)) => Some(properties),
            Some(_) => return Err(not_held(path, "properties")),
            None => None,
        };
        for (name, schema) in properties.into_iter().flatten() {
            self.node(schema, &format!("{path}/properties/{name}"))?;
        }
        // The converter forgets a name that is not among the properties.
        if let Some(required) = fields.get("required") {
            let known = |name: &Value| {
                let name = name.as_str();
                name.is_some_and(|name| properties.is_some_and(|p| p.contains_key(name)))
            };
            if !required.as_array().is_some_and(|r| r.iter().all(known)) {
                return Err(not_held(path, "required"));
            }
        }
        match fields.get("additionalProperties") {
            None | Some(Value::Bool(_)) => Ok(()),
            Some(schema) => self.node(schema, &format!("{path}/additionalProperties")),
        }
    }

    fn array(&mut self, fields: &'a Map<String, Value>, path: &str) -> Result<(), String> {
        let (least, most) = range(fields, "minItems", "maxItems", path)?;
        let Some(prefix) = fields.get("prefixItems") else {
            return match fields.get("items") {
                Some(items) => self.node(items, &format!("{path}/items")),
                None => Ok(()),
            };
        };
        // Exactly these items, however many the other keywords allow.
        self.each(prefix, &format!("{path}/prefixItems"))?;
        let n = prefix.as_array().map_or(0, Vec::len) as u64;
        if fields.contains_key("items") {
            return Err(not_held(path, "items"));
        }
        if least.is_some_and(|least| least != n) {
            return Err(not_held(path, "minItems"));
        }
        if most.is_some_and(|most| most != n) {
            return Err(not_held(path, "maxItems"));
        }
        Ok(())
    }

    fn string(&mut self, fields: &'a Map<String, Value>, path: &str) -> Result<(), String> {
        let (least, most) = range(fields, "minLength", "maxLength", path)?;
        // One of the three is applied, and the others are not.
        let pattern = fields.get("pattern");
        let format = fields.get("format");
        if pattern.is_some() && format.is_some() {
            return Err(not_held(path, "format"));
        }
        if pattern.or(format).is_some() && least.or(most).is_some() {
            let name = if least.is_some() {
                "minLength"
            } else {
                "maxLength"
            };
            return Err(not_held(path, name));
        }
        if let Some(pattern) = pattern {
            let pattern = pattern.as_str().filter(|p| p.len() <= MAX_PATTERN);
            let pattern = pattern.ok_or_else(|| not_held(path, "pattern"))?;
            self.patterns.push((path.to_string(), pattern));
        }
        match format {
            Some(name) if !FORMATS.iter().any(|known| name == known) => {
                Err(not_held(path, "format"))
            }
            _ => Ok(()),
        }
    }
}

/// Two counts, the first of them not above the second.
fn range(
    fields: &Map<String, Value>,
    least: &str,
    most: &str,
    path: &str,
) -> Result<(Option<u64>, Option<u64>), String> {
    let count = |name: &str| match fields.get(name) {
        None => Ok(None),
        Some(n) => match n.as_u64().filter(|n| *n <= i32::MAX as u64) {
            Some(n) => Ok(Some(n)),
            None => Err(not_held(path, name)),
        },
    };
    let (low, high) = (count(least)?, count(most)?);
    match low.zip(high) {
        Some((low, high)) if low > high => Err(not_held(path, most)),
        _ => Ok((low, high)),
    }
}

/// Bounds the converter can write out, and only one on each side.
fn integer(fields: &Map<String, Value>, path: &str) -> Result<(), String> {
    let bound = |inclusive: &str, exclusive: &str| {
        let (name, value) = match (fields.get(inclusive), fields.get(exclusive)) {
            (Some(_), Some(_)) => return Err(not_held(path, exclusive)),
            (Some(value), None) => (inclusive, value),
            (None, Some(value)) => (exclusive, value),
            (None, None) => return Ok(None),
        };
        // An integer has at most 16 digits in the grammar.
        let value = value.as_f64().filter(|n| n.abs() < 1e15);
        match value {
            Some(n) if name == exclusive => Ok(Some((n, 1.0))),
            Some(n) => Ok(Some((n, 0.0))),
            None => Err(not_held(path, name)),
        }
    };
    let low = bound("minimum", "exclusiveMinimum")?;
    let high = bound("maximum", "exclusiveMaximum")?;
    let low = low.map(|(n, step)| {
        if step > 0.0 {
            n.floor() + step
        } else {
            n.ceil()
        }
    });
    let high = high.map(|(n, step)| {
        if step > 0.0 {
            n.ceil() - step
        } else {
            n.floor()
        }
    });
    match low.zip(high) {
        Some((low, high)) if low > high => Err(format!("no integer fits the bounds at {path}")),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn why_not(schema: Value) -> String {
        grammar_for(&schema.to_string()).expect_err(&schema.to_string())
    }

    #[test]
    fn what_a_reply_can_be_held_to_passes() {
        for schema in [
            json!({}),
            json!({"type": "object"}),
            json!({"type": "object", "properties": {"a": {}}, "required": ["a"]}),
            json!({"type": "object", "additionalProperties": {"type": "number"}}),
            json!({"type": ["integer", "null"], "minimum": -3, "exclusiveMaximum": 9.5}),
            json!({"type": "array", "items": {"type": "boolean"}, "maxItems": 3}),
            json!({"type": "array", "prefixItems": [{}, {}], "minItems": 2, "maxItems": 2}),
            json!({"type": "string", "minLength": 1, "maxLength": 9}),
            json!({"type": "string", "format": "uuid"}),
            json!({"type": "string", "pattern": "^[a-z]{2,5}$"}),
            json!({"type": "string", "enum": ["a"], "title": "t", "default": "a"}),
            json!({"const": 3}),
            json!({"oneOf": [{"type": "null"}, {"type": "string"}], "discriminator": {}}),
            json!({"$ref": "#/$defs/a", "$defs": {"a": {"type": "object", "properties": {
                "next": {"anyOf": [{"$ref": "#/$defs/a"}, {"type": "null"}]}}}}}),
        ] {
            let grammar = grammar_for(&schema.to_string());
            let grammar = grammar.unwrap_or_else(|e| panic!("{schema}: {e}"));
            assert!(grammar.contains("root ::= "), "{schema}: {grammar}");
        }
    }

    /// llama.cpp's converter takes nearly all of these, and drops the keyword.
    #[test]
    fn what_would_be_dropped_is_refused_by_name() {
        for (keyword, schema) in [
            ("minimum", json!({"type": "number", "minimum": 0})),
            ("multipleOf", json!({"type": "integer", "multipleOf": 5})),
            (
                "exclusiveMinimum",
                json!({"type": "integer", "minimum": 1, "exclusiveMinimum": 1}),
            ),
            ("maximum", json!({"type": "integer", "maximum": 1e20})),
            ("uniqueItems", json!({"type": "array", "uniqueItems": true})),
            (
                "maxItems",
                json!({"type": "array", "minItems": 3, "maxItems": 2}),
            ),
            (
                "minItems",
                json!({"type": "array", "prefixItems": [{}], "minItems": 0}),
            ),
            (
                "items",
                json!({"type": "array", "prefixItems": [{}], "items": {}}),
            ),
            (
                "minProperties",
                json!({"type": "object", "minProperties": 1}),
            ),
            (
                "patternProperties",
                json!({"type": "object", "patternProperties": {}}),
            ),
            (
                "required",
                json!({"type": "object", "properties": {"a": {}}, "required": ["b"]}),
            ),
            ("format", json!({"type": "string", "format": "email"})),
            (
                "format",
                json!({"type": "string", "format": "date", "pattern": "^a$"}),
            ),
            (
                "maxLength",
                json!({"type": "string", "pattern": "^a+$", "maxLength": 3}),
            ),
            ("minLength", json!({"type": "string", "minLength": -1})),
            ("pattern", json!({"type": "string", "pattern": "a"})),
            ("pattern", json!({"type": "string", "pattern": "^(?=a)b$"})),
            ("pattern", json!({"type": "string", "pattern": "^(a$"})),
            ("allOf", json!({"allOf": [{"type": "string"}]})),
            ("not", json!({"not": {"type": "string"}})),
            ("type", json!({"type": "date"})),
            ("type", json!({"type": ["string", "string"]})),
            ("type", json!({"anyOf": [{}], "type": "object"})),
            ("enum", json!({"enum": []})),
            (
                "minLength",
                json!({"$ref": "#/$defs/a", "minLength": 1, "$defs": {"a": {}}}),
            ),
            ("$ref", json!({"$ref": "https://example.com/a"})),
            (
                "nullable",
                json!({"type": "object", "properties": {"a": {"nullable": true}}}),
            ),
        ] {
            let why = why_not(schema);
            assert!(
                why.starts_with(&format!("`{keyword}` at #")),
                "{keyword}: {why}"
            );
        }
        assert!(why_not(json!({"$ref": "#/$defs/b"})).contains("not there"));
        assert!(why_not(json!({"type": "integer", "minimum": 2, "maximum": 1})).contains("fits"));
        assert!(why_not(json!(true)).contains("not a schema object"));
        assert!(grammar_for("{").is_err());
    }

    /// The converter recurses, and a crash in it would take the daemon along.
    #[test]
    fn a_huge_schema_is_refused_or_converted_and_never_crashes() {
        let many = |n: usize| {
            let fields = (0..n).map(|i| (format!("p{i}"), json!({"type": "null"})));
            json!({"type": "object", "properties": Map::from_iter(fields)})
        };
        assert!(why_not(many(MAX_NODES)).contains("more than"));
        assert!(why_not(json!({"title": "x".repeat(MAX_BYTES)})).contains("larger"));
        let started = std::time::Instant::now();
        grammar_for(&many(MAX_NODES - 1).to_string()).unwrap();
        eprintln!(
            "{} optional properties: {:?}",
            MAX_NODES - 1,
            started.elapsed()
        );

        let chain = (0..MAX_NODES - 2).map(|i| {
            let next = format!("#/$defs/d{}", i + 1);
            (format!("d{i}"), json!({"$ref": next}))
        });
        let mut defs = Map::from_iter(chain);
        defs.insert(format!("d{}", MAX_NODES - 2), json!({"type": "null"}));
        grammar_for(&json!({"$ref": "#/$defs/d0", "$defs": defs}).to_string()).unwrap();

        let name = "\u{e9}".repeat(30_000);
        let long = json!({"type": "object", "properties": {name: {"type": "null"}}});
        grammar_for(&long.to_string()).unwrap();
        let long = json!({"type": "string", "pattern": format!("^{}$", "a".repeat(MAX_PATTERN))});
        assert!(why_not(long).starts_with("`pattern`"));
    }
}
