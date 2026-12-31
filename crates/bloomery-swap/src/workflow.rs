use crate::config::SourceKind;
use crate::error::SwapError;
use serde_json::{json, Map, Value};

const SKIP_TYPES: &[&str] = &["MarkdownNote", "Note", "Reroute"];

/// Inject `prompt` into the saved workflow and return a ComfyUI API prompt.
pub fn prepare_api_prompt(
    workflow_json: &str,
    prompt: &str,
    node_id: u32,
) -> Result<Value, SwapError> {
    let mut root: Value = serde_json::from_str(workflow_json)
        .map_err(|e| SwapError::Workflow(format!("workflow JSON: {e}")))?;
    if root.get("nodes").and_then(Value::as_array).is_some() {
        refuse_subgraphs(&root)?;
        inject_ui_prompt(&mut root, prompt, node_id)?;
        ui_to_api(&root)
    } else {
        inject_api_prompt(&mut root, prompt, node_id)?;
        Ok(root)
    }
}

/// Which input of the prompt node holds the text: `prompt` on the Qwen image
/// encoder, `text` on ComfyUI's own `CLIPTextEncode`.
fn prompt_input(inputs: &Map<String, Value>) -> &'static str {
    if !inputs.contains_key("prompt") && inputs.contains_key("text") {
        "text"
    } else {
        "prompt"
    }
}

/// [`ui_to_api`] knows plain nodes only. ComfyUI expands a subgraph while it
/// exports, so that export is the file to use.
fn refuse_subgraphs(root: &Value) -> Result<(), SwapError> {
    let subgraphs = root
        .pointer("/definitions/subgraphs")
        .and_then(Value::as_array);
    if subgraphs.is_some_and(|list| !list.is_empty()) {
        return Err(SwapError::Workflow(
            "the workflow has subgraphs; save it in ComfyUI with Export (API) and use that file"
                .into(),
        ));
    }
    Ok(())
}

/// Give the seeds in an API prompt new values, counting up from `seed`, so
/// that the same words do not make the same video twice. A seed that comes
/// from another node stays linked.
pub fn set_seeds(api: &mut Value, mut seed: u64) {
    let Some(nodes) = api.as_object_mut() else {
        return;
    };
    for node in nodes.values_mut() {
        let Some(inputs) = node.get_mut("inputs").and_then(Value::as_object_mut) else {
            continue;
        };
        for name in ["seed", "noise_seed"] {
            if let Some(value) = inputs.get_mut(name).filter(|v| v.is_u64()) {
                *value = json!(seed);
                seed += 1;
            }
        }
    }
}

/// Have node `node_id` load `name`, a file in ComfyUI's input folder. A video
/// goes into `file` on ComfyUI's own `LoadVideo`, `video` on VideoHelperSuite's.
pub fn set_source(
    api: &mut Value,
    kind: SourceKind,
    name: &str,
    node_id: u32,
) -> Result<(), SwapError> {
    let (noun, names): (_, &[&str]) = match kind {
        SourceKind::Picture => ("image", &["image"]),
        SourceKind::Video => ("video", &["file", "video"]),
    };
    let input = api
        .get_mut(node_id.to_string())
        .and_then(|node| node.get_mut("inputs"))
        .and_then(Value::as_object_mut)
        .and_then(|inputs| {
            let input = names.iter().find(|name| inputs.contains_key(**name))?;
            inputs.get_mut(*input)
        });
    // A link would mean that another node picks the file.
    match input {
        Some(value) if !value.is_array() => *value = json!(name),
        _ => {
            return Err(SwapError::Workflow(format!(
                "{noun} node {node_id} not found, or loads no {noun}"
            )))
        }
    }
    if kind == SourceKind::Video {
        // The whole sound comes from the same file: `LoadVideo` would have to
        // unpack every picture for it.
        for node in api.as_object_mut().into_iter().flat_map(|n| n.values_mut()) {
            if node["class_type"] == "LoadAudio" {
                node["inputs"]["audio"] = json!(name);
            }
        }
    }
    Ok(())
}

/// Set the number that node `node_id` holds in `input`.
pub fn set_number(
    api: &mut Value,
    node_id: u32,
    input: &str,
    number: i64,
) -> Result<(), SwapError> {
    match api.pointer_mut(&format!("/{node_id}/inputs/{input}")) {
        Some(value) if value.is_number() => {
            *value = json!(number);
            Ok(())
        }
        _ => Err(SwapError::Workflow(format!(
            "node {node_id} not found, or holds no number as its {input}"
        ))),
    }
}

fn inject_ui_prompt(root: &mut Value, prompt: &str, node_id: u32) -> Result<(), SwapError> {
    let nodes = root
        .get_mut("nodes")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| SwapError::Workflow("UI workflow missing nodes".into()))?;
    let node = nodes
        .iter_mut()
        .find(|n| n.get("id").and_then(Value::as_u64) == Some(u64::from(node_id)))
        .ok_or_else(|| SwapError::Workflow(format!("prompt node {node_id} not found")))?;
    if let Some(named) = node
        .get_mut("widgets_values_named")
        .and_then(Value::as_object_mut)
    {
        named.insert(
            prompt_input(named).into(),
            Value::String(prompt.to_string()),
        );
    }
    if let Some(values) = node.get_mut("widgets_values").and_then(Value::as_array_mut) {
        if values.is_empty() {
            values.push(Value::String(prompt.to_string()));
        } else {
            values[0] = Value::String(prompt.to_string());
        }
    }
    Ok(())
}

fn inject_api_prompt(root: &mut Value, prompt: &str, node_id: u32) -> Result<(), SwapError> {
    let key = node_id.to_string();
    let node = root
        .get_mut(&key)
        .ok_or_else(|| SwapError::Workflow(format!("prompt node {node_id} not found")))?;
    let inputs = node
        .get_mut("inputs")
        .and_then(Value::as_object_mut)
        .ok_or_else(|| SwapError::Workflow(format!("API node {node_id} missing inputs")))?;
    inputs.insert(
        prompt_input(inputs).into(),
        Value::String(prompt.to_string()),
    );
    Ok(())
}

fn ui_to_api(root: &Value) -> Result<Value, SwapError> {
    let nodes = root
        .get("nodes")
        .and_then(Value::as_array)
        .ok_or_else(|| SwapError::Workflow("UI workflow missing nodes".into()))?;
    let links = root
        .get("links")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut link_origin = std::collections::HashMap::new();
    for link in &links {
        let arr = link
            .as_array()
            .ok_or_else(|| SwapError::Workflow("workflow link is not an array".into()))?;
        if arr.len() < 5 {
            return Err(SwapError::Workflow("workflow link is too short".into()));
        }
        let link_id = arr[0]
            .as_u64()
            .ok_or_else(|| SwapError::Workflow("workflow link id is not an integer".into()))?;
        let origin_id = arr[1]
            .as_u64()
            .ok_or_else(|| SwapError::Workflow("workflow link origin is not an integer".into()))?;
        let origin_slot = arr[2]
            .as_u64()
            .ok_or_else(|| SwapError::Workflow("workflow link slot is not an integer".into()))?;
        link_origin.insert(link_id, (origin_id, origin_slot));
    }

    let mut api = Map::new();
    for node in nodes {
        let node_type = node
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| SwapError::Workflow("node missing type".into()))?;
        if SKIP_TYPES.contains(&node_type) {
            continue;
        }
        let id = node
            .get("id")
            .and_then(Value::as_u64)
            .ok_or_else(|| SwapError::Workflow("node missing id".into()))?;
        let mut inputs = Map::new();
        let named = node.get("widgets_values_named").and_then(Value::as_object);
        let widgets = node
            .get("widgets_values")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let mut widget_idx = 0usize;
        if let Some(node_inputs) = node.get("inputs").and_then(Value::as_array) {
            for input in node_inputs {
                let name = input
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| SwapError::Workflow("input missing name".into()))?;
                if let Some(link_id) = input.get("link").and_then(Value::as_u64) {
                    let (origin_id, origin_slot) =
                        link_origin.get(&link_id).copied().ok_or_else(|| {
                            SwapError::Workflow(format!("unknown workflow link {link_id}"))
                        })?;
                    inputs.insert(
                        name.to_string(),
                        json!([origin_id.to_string(), origin_slot]),
                    );
                    continue;
                }
                if input.get("widget").is_none() {
                    continue;
                }
                if let Some(value) = named.and_then(|m| m.get(name)).cloned() {
                    inputs.insert(name.to_string(), value);
                } else if let Some(value) = widgets.get(widget_idx).cloned() {
                    inputs.insert(name.to_string(), value);
                    widget_idx += 1;
                }
            }
        }
        api.insert(
            id.to_string(),
            json!({
                "class_type": node_type,
                "inputs": inputs,
            }),
        );
    }
    Ok(Value::Object(api))
}
