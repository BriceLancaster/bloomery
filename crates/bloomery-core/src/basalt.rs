//! `.basalt` pack metadata reader.
//!
//! A pack starts with magic `BASALTMF` and a 64 KiB header. The `meta`
//! section is JSON and carries `gguf_kv`, the source GGUF keys the engine
//! itself reads. This module turns those keys into [`GgufMeta`] so the
//! pager can window a pack the same way it windows a GGUF, except that
//! KV bytes per token come from Basalt's `/v1/native/geometry` (or a
//! declared override), never from the f16 GGUF formula.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use serde_json::Value;

use crate::gguf::{meta_from_kvs, GgufError, GgufMeta, GgufValue};

const MAGIC: &[u8; 8] = b"BASALTMF";
const HEADER_BYTES: u64 = 64 << 10;
const SECTION_ENTRY_BYTES: usize = 128;
const MAX_SECTIONS: u32 = ((HEADER_BYTES as usize - 64) / SECTION_ENTRY_BYTES) as u32;

/// Reads `meta.gguf_kv` from a `.basalt` pack and builds [`GgufMeta`].
pub fn parse_basalt_meta(path: &Path) -> Result<GgufMeta, GgufError> {
    let file_len = std::fs::metadata(path)
        .map_err(|e| GgufError::Basalt(format!("{}: {e}", path.display())))?
        .len();
    let mut file = File::open(path)
        .map_err(|e| GgufError::Basalt(format!("{}: {e}", path.display())))?;

    let mut magic = [0u8; 8];
    file.read_exact(&mut magic).map_err(|e| {
        GgufError::Basalt(format!("{}: truncated pack header: {e}", path.display()))
    })?;
    if &magic != MAGIC {
        return Err(GgufError::Basalt(format!(
            "{}: not a .basalt pack (missing BASALTMF magic)",
            path.display()
        )));
    }
    let mut header = vec![0u8; HEADER_BYTES as usize];
    header[..8].copy_from_slice(&magic);
    file.read_exact(&mut header[8..]).map_err(|e| {
        GgufError::Basalt(format!("{}: truncated pack header: {e}", path.display()))
    })?;
    let version = u32::from_le_bytes(header[8..12].try_into().unwrap());
    if version != 2 && version != 3 {
        return Err(GgufError::Basalt(format!(
            "{}: unsupported .basalt version {version}",
            path.display()
        )));
    }
    let n_sections = u32::from_le_bytes(header[12..16].try_into().unwrap());
    if n_sections == 0 || n_sections > MAX_SECTIONS {
        return Err(GgufError::Basalt(format!(
            "{}: pack section count {n_sections} is out of range",
            path.display()
        )));
    }
    let part = header[24];
    if part != 0 {
        return Err(GgufError::Basalt(format!(
            "{}: not part 1 of the pack",
            path.display()
        )));
    }

    let mut meta_off = None;
    let mut meta_len = None;
    for i in 0..n_sections as usize {
        let start = 64 + i * SECTION_ENTRY_BYTES;
        let entry = &header[start..start + SECTION_ENTRY_BYTES];
        let name = section_name(&entry[..64]);
        if name == "meta" {
            meta_off = Some(u64::from_le_bytes(entry[64..72].try_into().unwrap()));
            meta_len = Some(u64::from_le_bytes(entry[72..80].try_into().unwrap()));
            let section_part = entry[112];
            if section_part != 0 {
                return Err(GgufError::Basalt(format!(
                    "{}: meta section is not in part 1",
                    path.display()
                )));
            }
            break;
        }
    }
    let (offset, bytes) = match (meta_off, meta_len) {
        (Some(offset), Some(bytes)) => (offset, bytes),
        _ => {
            return Err(GgufError::Basalt(format!(
                "{}: pack has no meta section",
                path.display()
            )))
        }
    };
    if bytes == 0 || offset.saturating_add(bytes) > file_len {
        return Err(GgufError::Basalt(format!(
            "{}: meta section is truncated",
            path.display()
        )));
    }

    file.seek(SeekFrom::Start(offset)).map_err(|e| {
        GgufError::Basalt(format!("{}: cannot seek to meta: {e}", path.display()))
    })?;
    let mut raw = vec![0u8; bytes as usize];
    file.read_exact(&mut raw).map_err(|e| {
        GgufError::Basalt(format!("{}: cannot read meta: {e}", path.display()))
    })?;
    let doc: Value = serde_json::from_slice(&raw).map_err(|e| {
        GgufError::Basalt(format!("{}: meta is not JSON: {e}", path.display()))
    })?;
    let kv = doc.get("gguf_kv").ok_or_else(|| {
        GgufError::Basalt(format!("{}: meta has no gguf_kv object", path.display()))
    })?;
    let obj = kv.as_object().ok_or_else(|| {
        GgufError::Basalt(format!("{}: meta.gguf_kv is not an object", path.display()))
    })?;

    let mut kvs = HashMap::new();
    for (key, value) in obj {
        kvs.insert(key.clone(), json_to_gguf_value(value));
    }
    meta_from_kvs(&kvs, file_len)
}

fn section_name(raw: &[u8]) -> String {
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    String::from_utf8_lossy(&raw[..end]).into_owned()
}

fn json_to_gguf_value(value: &Value) -> GgufValue {
    match value {
        Value::Bool(v) => GgufValue::Bool(*v),
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                if u <= u32::MAX as u64 {
                    GgufValue::U32(u as u32)
                } else {
                    GgufValue::U64(u)
                }
            } else if let Some(i) = n.as_i64() {
                if i >= 0 && i <= u32::MAX as i64 {
                    GgufValue::U32(i as u32)
                } else {
                    GgufValue::I64(i)
                }
            } else {
                GgufValue::F64(n.as_f64().unwrap_or(0.0))
            }
        }
        Value::String(s) => GgufValue::Str(s.clone()),
        Value::Array(_) => GgufValue::Array,
        _ => GgufValue::Array,
    }
}

/// Writes a one-file version-2 pack that holds only a `meta` section.
/// Used by GPU-free tests; not a production pack builder.
pub fn write_test_pack(path: &Path, gguf_kv: &Value) -> std::io::Result<()> {
    let meta = serde_json::json!({ "version": 2, "gguf_kv": gguf_kv });
    let meta_bytes = serde_json::to_vec(&meta).expect("test meta serializes");
    let section_align = 2u64 << 20;
    let meta_off = section_align;
    let file_bytes = meta_off + meta_bytes.len() as u64;

    let mut header = vec![0u8; HEADER_BYTES as usize];
    header[..8].copy_from_slice(MAGIC);
    header[8..12].copy_from_slice(&2u32.to_le_bytes());
    header[12..16].copy_from_slice(&1u32.to_le_bytes());
    header[16..24].copy_from_slice(&file_bytes.to_le_bytes());
    // part = 0, extra_parts = 0

    let mut name = [0u8; 64];
    name[..4].copy_from_slice(b"meta");
    header[64..128].copy_from_slice(&name);
    header[128..136].copy_from_slice(&meta_off.to_le_bytes());
    header[136..144].copy_from_slice(&(meta_bytes.len() as u64).to_le_bytes());

    let mut out = header;
    out.resize(meta_off as usize, 0);
    out.extend_from_slice(&meta_bytes);
    std::fs::write(path, out)
}
