//! GGUF v3 metadata reader.
//!
//! Reads only the header and key-value metadata section of a GGUF file
//! (magic, version, tensor_count, kv_count, then typed key-value pairs).
//! Tensor data itself is never read; `weights_bytes` is derived from the
//! file's total size on disk.

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

/// A subset of the parsed GGUF metadata needed to compute paging geometry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufMeta {
    pub arch: String,
    /// Blocks that actually serve tokens: `{arch}.block_count` minus
    /// `{arch}.nextn_predict_layers` (gguf-geometry R6 (SPEC.md)). `block_count`
    /// is the raw declared count and includes MTP layers, which are not serving
    /// layers; `attention_layers` and the recurrent-layer count below are both
    /// derived from this serving count, never from the raw one.
    pub layers: u32,
    /// Layers that own a KV cache. `layers / {arch}.full_attention_interval`
    /// when that key is present (llama.cpp: layer i is full attention iff
    /// (i+1) % interval == 0), else `layers`. Spec 2026-08-22 turn-5 §2.
    pub attention_layers: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub training_ctx: u32,
    pub weights_bytes: u64,
    /// The STATED `{arch}.attention.value_length`, verbatim — `None` means
    /// unstated (a pre-R9 file, or a file that simply doesn't state it),
    /// which reads as the dense identity downstream (geometry.rs's pre-R9
    /// formula), never 0. gguf-geometry R9 (SPEC.md): present when K and V
    /// are stored at different widths (MLA), e.g. deepseek2's key_length 192
    /// / value_length 128. Measured branch H-b (assay
    /// docs/superpowers/evidence/mla-kv-2026-08-27/): bloomery reads this
    /// value verbatim and does not derive it from any latent-space dims.
    pub value_length: Option<u32>,
    /// Per-context constant for the recurrent (Gated-DeltaNet / SSM) layers:
    /// sum over `layers - attention_layers` of `[(conv_kernel-1) *
    /// (inner_size + 2*group_count*state_size) + state_size*inner_size] * 4`
    /// bytes (llama.cpp's `n_embd_r + n_embd_s`, f32). 0 when the
    /// `{arch}.ssm.*` keys are absent. Independent of the window. 0 when
    /// any of the four keys is absent — a partial set is not modeled,
    /// recorded in the turn-5 spec (2026-08-22 §2).
    pub recurrent_state_bytes: u64,
}

/// Errors that can occur while parsing a GGUF file's metadata.
#[derive(Debug)]
pub enum GgufError {
    BadMagic,
    UnsupportedVersion(u32),
    MissingKey(String),
    Io(std::io::Error),
    /// A `.basalt` pack that could not be read as paging geometry.
    Basalt(String),
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GgufError::BadMagic => write!(f, "bad GGUF magic"),
            GgufError::UnsupportedVersion(v) => write!(f, "unsupported GGUF version: {v}"),
            GgufError::MissingKey(k) => write!(f, "missing GGUF key: {k}"),
            GgufError::Io(e) => write!(f, "GGUF I/O error: {e}"),
            GgufError::Basalt(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for GgufError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            GgufError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for GgufError {
    fn from(e: std::io::Error) -> Self {
        GgufError::Io(e)
    }
}

/// A value read from the GGUF key-value metadata section.
///
/// `Array` intentionally discards its contents: none of the metadata this
/// parser needs lives inside array values, so elements are read only far
/// enough to skip past them correctly.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array,
}

// GGUF value type tags (see the GGUF spec's `gguf_metadata_value_type` enum).
const GGUF_TYPE_U8: u32 = 0;
const GGUF_TYPE_I8: u32 = 1;
const GGUF_TYPE_U16: u32 = 2;
const GGUF_TYPE_I16: u32 = 3;
const GGUF_TYPE_U32: u32 = 4;
const GGUF_TYPE_I32: u32 = 5;
const GGUF_TYPE_F32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGUF_TYPE_U64: u32 = 10;
const GGUF_TYPE_I64: u32 = 11;
const GGUF_TYPE_F64: u32 = 12;

fn read_exact_buf<R: Read>(reader: &mut R, n: usize) -> io::Result<Vec<u8>> {
    let mut buf = vec![0u8; n];
    reader.read_exact(&mut buf)?;
    Ok(buf)
}

fn read_u32<R: Read>(reader: &mut R) -> io::Result<u32> {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64<R: Read>(reader: &mut R) -> io::Result<u64> {
    let mut buf = [0u8; 8];
    reader.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_i8<R: Read>(reader: &mut R) -> io::Result<i8> {
    let mut buf = [0u8; 1];
    reader.read_exact(&mut buf)?;
    Ok(buf[0] as i8)
}

fn read_u8<R: Read>(reader: &mut R) -> io::Result<u8> {
    let mut buf = [0u8; 1];
    reader.read_exact(&mut buf)?;
    Ok(buf[0])
}

fn read_u16<R: Read>(reader: &mut R) -> io::Result<u16> {
    let mut buf = [0u8; 2];
    reader.read_exact(&mut buf)?;
    Ok(u16::from_le_bytes(buf))
}

fn read_i16<R: Read>(reader: &mut R) -> io::Result<i16> {
    let mut buf = [0u8; 2];
    reader.read_exact(&mut buf)?;
    Ok(i16::from_le_bytes(buf))
}

fn read_i32<R: Read>(reader: &mut R) -> io::Result<i32> {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf)?;
    Ok(i32::from_le_bytes(buf))
}

fn read_f32<R: Read>(reader: &mut R) -> io::Result<f32> {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf)?;
    Ok(f32::from_le_bytes(buf))
}

fn read_i64<R: Read>(reader: &mut R) -> io::Result<i64> {
    let mut buf = [0u8; 8];
    reader.read_exact(&mut buf)?;
    Ok(i64::from_le_bytes(buf))
}

fn read_f64<R: Read>(reader: &mut R) -> io::Result<f64> {
    let mut buf = [0u8; 8];
    reader.read_exact(&mut buf)?;
    Ok(f64::from_le_bytes(buf))
}

/// Rejects a file-provided length before it is used for an allocation or a
/// loop bound. Every byte a well-formed GGUF file claims a string/array
/// holds (or a kv pair count) must actually fit inside the file, so any
/// declared length greater than the file's own size is corrupt data — never
/// a reason to attempt a multi-terabyte allocation or an unbounded loop.
fn check_len_bound(len: u64, file_len: u64) -> io::Result<()> {
    if len > file_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("declared length {len} exceeds file size {file_len} bytes"),
        ));
    }
    Ok(())
}

fn read_gguf_string<R: Read>(reader: &mut R, file_len: u64) -> io::Result<String> {
    let len = read_u64(reader)?;
    check_len_bound(len, file_len)?;
    let bytes = read_exact_buf(reader, len as usize)?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// Reads one typed value for the given type tag, discarding array payloads
/// element-by-element (strings inside arrays each carry their own length).
fn read_gguf_value<R: Read>(reader: &mut R, type_tag: u32, file_len: u64) -> io::Result<GgufValue> {
    match type_tag {
        GGUF_TYPE_U8 => Ok(GgufValue::U8(read_u8(reader)?)),
        GGUF_TYPE_I8 => Ok(GgufValue::I8(read_i8(reader)?)),
        GGUF_TYPE_U16 => Ok(GgufValue::U16(read_u16(reader)?)),
        GGUF_TYPE_I16 => Ok(GgufValue::I16(read_i16(reader)?)),
        GGUF_TYPE_U32 => Ok(GgufValue::U32(read_u32(reader)?)),
        GGUF_TYPE_I32 => Ok(GgufValue::I32(read_i32(reader)?)),
        GGUF_TYPE_F32 => Ok(GgufValue::F32(read_f32(reader)?)),
        GGUF_TYPE_BOOL => Ok(GgufValue::Bool(read_u8(reader)? != 0)),
        GGUF_TYPE_STRING => Ok(GgufValue::Str(read_gguf_string(reader, file_len)?)),
        GGUF_TYPE_U64 => Ok(GgufValue::U64(read_u64(reader)?)),
        GGUF_TYPE_I64 => Ok(GgufValue::I64(read_i64(reader)?)),
        GGUF_TYPE_F64 => Ok(GgufValue::F64(read_f64(reader)?)),
        GGUF_TYPE_ARRAY => {
            let elem_type = read_u32(reader)?;
            let len = read_u64(reader)?;
            check_len_bound(len, file_len)?;
            for _ in 0..len {
                // Discard: we only need to advance the cursor correctly.
                read_gguf_value(reader, elem_type, file_len)?;
            }
            Ok(GgufValue::Array)
        }
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unknown GGUF value type tag: {other}"),
        )),
    }
}

/// Reads the GGUF header and key-value metadata section into a map.
fn read_kv_map<R: Read>(
    reader: &mut R,
    kv_count: u64,
    file_len: u64,
) -> io::Result<HashMap<String, GgufValue>> {
    let mut kvs = HashMap::new();
    for _ in 0..kv_count {
        let key = read_gguf_string(reader, file_len)?;
        let type_tag = read_u32(reader)?;
        let value = read_gguf_value(reader, type_tag, file_len)?;
        kvs.insert(key, value);
    }
    Ok(kvs)
}

/// Looks up an integer-valued key, accepting either the `U32` or `U64` tag
/// (real-world GGUF files vary in which width they use for the same field).
fn lookup_int(kvs: &HashMap<String, GgufValue>, key: &str) -> Result<u64, GgufError> {
    match kvs.get(key) {
        Some(GgufValue::U32(v)) => Ok(*v as u64),
        Some(GgufValue::U64(v)) => Ok(*v),
        _ => Err(GgufError::MissingKey(key.to_string())),
    }
}

fn lookup_u32(kvs: &HashMap<String, GgufValue>, key: &str) -> Result<u32, GgufError> {
    lookup_int(kvs, key).map(|v| v as u32)
}

/// `Ok(None)` when `key` is absent; the usual error when it is present but not an integer.
fn lookup_u32_opt(kvs: &HashMap<String, GgufValue>, key: &str) -> Result<Option<u32>, GgufError> {
    if kvs.contains_key(key) {
        lookup_u32(kvs, key).map(Some)
    } else {
        Ok(None)
    }
}

/// gguf-geometry R6 (SPEC.md): `serving_block_count = block_count -
/// {arch}.nextn_predict_layers` when the MTP key is present and nonzero.
///
/// Multi-token-prediction layers are counted by `block_count` but never serve
/// a token, so charging them is a per-context over-charge on every term
/// derived from the block count. Origin: the REAP-48 prune left
/// `mtp_num_hidden_layers: 1` in the HF config, so `convert_hf_to_gguf` sized
/// `block_count = 40 + 1 = 41` and emitted `qwen35moe.nextn_predict_layers = 1`
/// while writing only 40 blocks of tensors (evidence
/// `docs/superpowers/evidence/2026-08-22-reap48-ours-prune-and-acceptance.md`,
/// BUG #3). `tools/flywheel/prune/prune.py` zeroes the key at conversion time,
/// which covers only artifacts this repo produces; this is the reader-side
/// defence, which covers a trapped GGUF from anywhere.
///
/// Absent or 0 means no MTP layers and the raw count stands, so on every model
/// without the key the result is `block_count` unchanged.
fn resolve_serving_block_count(
    kvs: &HashMap<String, GgufValue>,
    arch: &str,
    block_count: u32,
) -> Result<u32, GgufError> {
    let key = format!("{arch}.nextn_predict_layers");
    let mtp = lookup_u32_opt(kvs, &key)?.unwrap_or(0);
    if mtp == 0 {
        return Ok(block_count);
    }
    // `mtp > block_count` would wrap; `mtp == block_count` leaves zero serving
    // layers, which is not a model and would route kv_bytes_per_token to
    // geometry.rs's kv_per_token == 0 unbounded-window path — a silent "no
    // context limit" for a corrupt file. Refuse both, and name the key.
    block_count
        .checked_sub(mtp)
        .filter(|&serving| serving > 0)
        .ok_or_else(|| {
            GgufError::Io(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{key} {mtp} leaves no serving layers of block_count {block_count}"),
            ))
        })
}

fn resolve_attention_layers(
    kvs: &HashMap<String, GgufValue>,
    arch: &str,
    layers: u32,
) -> Result<u32, GgufError> {
    let key = format!("{arch}.full_attention_interval");
    match lookup_u32_opt(kvs, &key)? {
        None => Ok(layers),
        Some(0) => Err(GgufError::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{key} is zero"),
        ))),
        Some(k) => {
            let attention_layers = layers / k;
            // `layers / k == 0` means the interval is larger than
            // block_count: no layer satisfies llama.cpp's `(i+1) % k == 0`
            // rule. Mathematically that IS zero full-attention layers, but
            // zero routes `kv_bytes_per_token` to the kv_per_token == 0
            // unbounded-window path (geometry.rs) — a silent "this model
            // has no context limit at all" rather than the config error it
            // almost certainly is. Reject instead of laundering it through.
            if layers > 0 && attention_layers == 0 {
                return Err(GgufError::Io(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{key} exceeds block_count"),
                )));
            }
            Ok(attention_layers)
        }
    }
}

/// f32 bytes per recurrent layer x recurrent layers; 0 unless all four ssm keys are present.
fn resolve_recurrent_state_bytes(
    kvs: &HashMap<String, GgufValue>,
    arch: &str,
    recurrent_layers: u32,
) -> Result<u64, GgufError> {
    let (conv_kernel, state_size, group_count, inner_size) = (
        lookup_u32_opt(kvs, &format!("{arch}.ssm.conv_kernel"))?,
        lookup_u32_opt(kvs, &format!("{arch}.ssm.state_size"))?,
        lookup_u32_opt(kvs, &format!("{arch}.ssm.group_count"))?,
        lookup_u32_opt(kvs, &format!("{arch}.ssm.inner_size"))?,
    );
    let (Some(conv_kernel), Some(state_size), Some(group_count), Some(inner_size)) =
        (conv_kernel, state_size, group_count, inner_size)
    else {
        return Ok(0);
    };
    let conv_dim = u64::from(inner_size) + 2 * u64::from(group_count) * u64::from(state_size);
    let per_layer = u64::from(conv_kernel.saturating_sub(1)) * conv_dim
        + u64::from(state_size) * u64::from(inner_size);
    Ok(u64::from(recurrent_layers) * per_layer * 4)
}

fn lookup_string(kvs: &HashMap<String, GgufValue>, key: &str) -> Result<String, GgufError> {
    match kvs.get(key) {
        Some(GgufValue::Str(s)) => Ok(s.clone()),
        _ => Err(GgufError::MissingKey(key.to_string())),
    }
}

/// Resolves `head_dim`: prefers `{arch}.attention.key_length`, else falls
/// back to `{arch}.embedding_length / {arch}.attention.head_count`. In the
/// fallback branch both keys are required; `MissingKey` names whichever one
/// is absent.
fn resolve_head_dim(kvs: &HashMap<String, GgufValue>, arch: &str) -> Result<u32, GgufError> {
    let key_length_key = format!("{arch}.attention.key_length");
    if let Ok(v) = lookup_u32(kvs, &key_length_key) {
        return Ok(v);
    }

    let embedding_length_key = format!("{arch}.embedding_length");
    let head_count_key = format!("{arch}.attention.head_count");
    let embedding_length = lookup_u32(kvs, &embedding_length_key)?;
    let head_count = lookup_u32(kvs, &head_count_key)?;
    if head_count == 0 {
        return Err(GgufError::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{head_count_key} is zero"),
        )));
    }
    Ok(embedding_length / head_count)
}

/// Parses the metadata section of a GGUF v3 file at `path`.
pub fn parse_gguf_meta(path: &Path) -> Result<GgufMeta, GgufError> {
    let file_len = std::fs::metadata(path)?.len();
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);

    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        return Err(GgufError::BadMagic);
    }

    let version = read_u32(&mut reader)?;
    if version != 3 {
        return Err(GgufError::UnsupportedVersion(version));
    }

    let _tensor_count = read_u64(&mut reader)?;
    let kv_count = read_u64(&mut reader)?;
    check_len_bound(kv_count, file_len)?;

    let kvs = read_kv_map(&mut reader, kv_count, file_len)?;
    meta_from_kvs(&kvs, file_len)
}

/// Builds paging geometry from a GGUF-style key/value map.
///
/// Shared by the GGUF reader and the `.basalt` pack reader: a pack stores
/// the same source keys in `meta.gguf_kv`.
pub(crate) fn meta_from_kvs(
    kvs: &HashMap<String, GgufValue>,
    weights_bytes: u64,
) -> Result<GgufMeta, GgufError> {
    let arch = lookup_string(kvs, "general.architecture")?;
    let block_count = lookup_u32(kvs, &format!("{arch}.block_count"))?;
    // R6 first: every layer count below is derived from the serving count.
    let layers = resolve_serving_block_count(kvs, &arch, block_count)?;
    let kv_heads = lookup_u32(kvs, &format!("{arch}.attention.head_count_kv"))?;
    let head_dim = resolve_head_dim(kvs, &arch)?;
    let training_ctx = lookup_u32(kvs, &format!("{arch}.context_length"))?;
    // R9: the stated V width, verbatim. `None` when the key is absent — the
    // dense identity downstream, never 0.
    let value_length = lookup_u32_opt(kvs, &format!("{arch}.attention.value_length"))?;

    let attention_layers = resolve_attention_layers(kvs, &arch, layers)?;
    let recurrent_state_bytes =
        resolve_recurrent_state_bytes(kvs, &arch, layers.saturating_sub(attention_layers))?;

    Ok(GgufMeta {
        arch,
        layers,
        attention_layers,
        kv_heads,
        head_dim,
        training_ctx,
        weights_bytes,
        value_length,
        recurrent_state_bytes,
    })
}

/// True when `path` starts with the `.basalt` pack magic `BASALTMF`.
pub fn is_basalt_pack(path: &Path) -> bool {
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 8];
    file.read_exact(&mut magic).is_ok() && &magic == b"BASALTMF"
}

/// Parses paging geometry from a GGUF file or a `.basalt` pack.
///
/// `.basalt` packs are detected by magic `BASALTMF` and read through
/// [`crate::basalt::parse_basalt_meta`]. The f16 GGUF KV formula is not a
/// Basalt charge: callers that page a pack must replace `kv_per_token` with
/// `/v1/native/geometry` or a declared override.
pub fn parse_model_meta(path: &Path) -> Result<GgufMeta, GgufError> {
    if is_basalt_pack(path) {
        crate::basalt::parse_basalt_meta(path)
    } else {
        parse_gguf_meta(path)
    }
}
