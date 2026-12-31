//! A llama.cpp model small enough to write out here, so that the real engine
//! runs in a test without a download or a GPU. Its weights are noise: it
//! answers with nonsense, always the same.

use std::path::PathBuf;

const EMBD: usize = 32;
const FEED: usize = 32;
const HEADS: usize = 2;
const HEAD: usize = EMBD / HEADS;
const EXPERTS: usize = 4;
const CONV: usize = 4;

/// The space, which this kind of vocabulary writes as another character, and
/// pieces of more than one character, as a real vocabulary has them.
const PIECES: &[&str] = &[
    "{\"", "\":", "\",", "\"}", "},", "[{", "true", "name", "10", " ", "  ",
];

#[derive(Default)]
struct Gguf {
    head: Vec<u8>,
    keys: u64,
    tensors: Vec<(String, Vec<usize>)>,
}

fn text(out: &mut Vec<u8>, s: &[u8]) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s);
}

impl Gguf {
    fn key(&mut self, name: &str, kind: u32) {
        self.keys += 1;
        text(&mut self.head, name.as_bytes());
        self.head.extend(kind.to_le_bytes());
    }

    fn number(&mut self, name: &str, value: u32) {
        self.key(name, 4);
        self.head.extend(value.to_le_bytes());
    }

    fn fraction(&mut self, name: &str, value: f32) {
        self.key(name, 6);
        self.head.extend(value.to_le_bytes());
    }

    fn string(&mut self, name: &str, value: &str) {
        self.key(name, 8);
        text(&mut self.head, value.as_bytes());
    }

    fn list(&mut self, name: &str, kind: u32, items: &[Vec<u8>]) {
        self.key(name, 9);
        self.head.extend(kind.to_le_bytes());
        self.head.extend((items.len() as u64).to_le_bytes());
        for item in items {
            self.head.extend(item);
        }
    }
}

/// How a tiny model is built.
#[derive(Clone, Copy, PartialEq)]
#[allow(dead_code)]
pub enum Kind {
    /// Attention only, as in Qwen3 4B.
    Plain,
    /// A running state in every other layer, and experts, as in Qwen3.6.
    Hybrid,
}

/// Writes a model to a file of its own and says where it is. Another `seed`
/// is another model.
pub fn tiny_model(name: &str, kind: Kind, seed: u32) -> PathBuf {
    let mut g = Gguf::default();
    let arch = match kind {
        Kind::Plain => "llama",
        Kind::Hybrid => "qwen35moe",
    };
    g.string("general.architecture", arch);
    let mut numbers = vec![
        ("context_length", 2048),
        ("embedding_length", EMBD),
        ("block_count", 2),
        ("feed_forward_length", FEED),
        ("attention.head_count", HEADS),
    ];
    if kind == Kind::Hybrid {
        numbers.extend([
            ("attention.key_length", HEAD),
            ("attention.value_length", HEAD),
            ("full_attention_interval", 2),
            ("expert_count", EXPERTS),
            ("expert_used_count", 2),
            ("expert_feed_forward_length", FEED),
            ("expert_shared_feed_forward_length", FEED),
            ("ssm.conv_kernel", CONV),
            ("ssm.inner_size", EMBD),
            ("ssm.state_size", HEAD),
            ("ssm.time_step_rank", HEADS),
            ("ssm.group_count", HEADS),
        ]);
    }
    for (key, value) in numbers {
        g.number(&format!("{arch}.{key}"), value as u32);
    }
    g.fraction(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-5);
    if kind == Kind::Hybrid {
        let sections = [3u32, 3, 2, 0].map(|n| n.to_le_bytes().to_vec());
        g.list(&format!("{arch}.rope.dimension_sections"), 4, &sections);
    }

    // The special tokens, one for each ASCII character, and a few longer
    // ones. Noise in the other bytes would not even be UTF-8.
    let mut vocab: Vec<(String, u32)> =
        vec![("<unk>".into(), 2), ("<s>".into(), 3), ("</s>".into(), 3)];
    vocab.extend((0..128).map(|byte| (format!("<0x{byte:02X}>"), 6)));
    vocab.extend(
        PIECES
            .iter()
            .map(|piece| (piece.replace(' ', "\u{2581}"), 1)),
    );
    let each = |f: &dyn Fn(&(String, u32)) -> Vec<u8>| vocab.iter().map(f).collect::<Vec<_>>();
    g.string("tokenizer.ggml.model", "llama");
    let tokens = each(&|(token, _)| {
        let mut out = Vec::new();
        text(&mut out, token.as_bytes());
        out
    });
    g.list("tokenizer.ggml.tokens", 8, &tokens);
    g.list(
        "tokenizer.ggml.scores",
        6,
        &each(&|_| 0f32.to_le_bytes().to_vec()),
    );
    g.list(
        "tokenizer.ggml.token_type",
        5,
        &each(&|(_, kind)| kind.to_le_bytes().to_vec()),
    );
    g.number("tokenizer.ggml.bos_token_id", 1);
    g.number("tokenizer.ggml.eos_token_id", 2);

    let n = vocab.len();
    g.tensors = vec![
        ("token_embd.weight".into(), vec![EMBD, n]),
        ("output_norm.weight".into(), vec![EMBD]),
        ("output.weight".into(), vec![EMBD, n]),
    ];
    for layer in 0..2 {
        let tensors = match (kind, layer) {
            (Kind::Plain, _) => plain_layer(),
            (Kind::Hybrid, 0) => [running_layer(), experts()].concat(),
            (Kind::Hybrid, _) => [gated_layer(), experts()].concat(),
        };
        let named = tensors.into_iter();
        g.tensors
            .extend(named.map(|(name, dims)| (format!("blk.{layer}.{name}"), dims)));
    }

    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend((g.tensors.len() as u64).to_le_bytes());
    out.extend(g.keys.to_le_bytes());
    out.extend(&g.head);
    let mut weights = Vec::new();
    let mut noise = seed;
    for (tensor, dims) in &g.tensors {
        text(&mut out, tensor.as_bytes());
        out.extend((dims.len() as u32).to_le_bytes());
        for dim in dims {
            out.extend((*dim as u64).to_le_bytes());
        }
        out.extend(0u32.to_le_bytes()); // f32
        weights.resize(weights.len().next_multiple_of(32), 0);
        out.extend((weights.len() as u64).to_le_bytes());
        for _ in 0..dims.iter().product() {
            noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let weight = (noise >> 8) as f32 / (1 << 24) as f32 - 0.5;
            weights.extend(weight.to_le_bytes());
        }
    }
    out.resize(out.len().next_multiple_of(32), 0);
    out.extend(weights);
    let path = std::env::temp_dir().join(format!("bloomery-{name}-{}.gguf", std::process::id()));
    std::fs::write(&path, out).unwrap();
    path
}

type Tensors = Vec<(&'static str, Vec<usize>)>;

fn plain_layer() -> Tensors {
    vec![
        ("attn_norm.weight", vec![EMBD]),
        ("attn_q.weight", vec![EMBD, EMBD]),
        ("attn_k.weight", vec![EMBD, EMBD]),
        ("attn_v.weight", vec![EMBD, EMBD]),
        ("attn_output.weight", vec![EMBD, EMBD]),
        ("ffn_norm.weight", vec![EMBD]),
        ("ffn_gate.weight", vec![EMBD, FEED]),
        ("ffn_down.weight", vec![FEED, EMBD]),
        ("ffn_up.weight", vec![EMBD, FEED]),
    ]
}

/// The gated delta net of Qwen3.6, which keeps a state.
fn running_layer() -> Tensors {
    vec![
        ("attn_norm.weight", vec![EMBD]),
        ("attn_qkv.weight", vec![EMBD, 3 * EMBD]),
        ("attn_gate.weight", vec![EMBD, EMBD]),
        ("ssm_conv1d.weight", vec![CONV, 3 * EMBD]),
        ("ssm_dt.bias", vec![HEADS]),
        ("ssm_a", vec![HEADS]),
        ("ssm_beta.weight", vec![EMBD, HEADS]),
        ("ssm_alpha.weight", vec![EMBD, HEADS]),
        ("ssm_norm.weight", vec![HEAD]),
        ("ssm_out.weight", vec![EMBD, EMBD]),
    ]
}

/// Its attention, whose queries bring a gate.
fn gated_layer() -> Tensors {
    vec![
        ("attn_norm.weight", vec![EMBD]),
        ("attn_q.weight", vec![EMBD, 2 * EMBD]),
        ("attn_k.weight", vec![EMBD, EMBD]),
        ("attn_v.weight", vec![EMBD, EMBD]),
        ("attn_output.weight", vec![EMBD, EMBD]),
        ("attn_q_norm.weight", vec![HEAD]),
        ("attn_k_norm.weight", vec![HEAD]),
    ]
}

fn experts() -> Tensors {
    vec![
        ("post_attention_norm.weight", vec![EMBD]),
        ("ffn_gate_inp.weight", vec![EMBD, EXPERTS]),
        ("ffn_gate_exps.weight", vec![EMBD, FEED, EXPERTS]),
        ("ffn_down_exps.weight", vec![FEED, EMBD, EXPERTS]),
        ("ffn_up_exps.weight", vec![EMBD, FEED, EXPERTS]),
        ("ffn_gate_inp_shexp.weight", vec![EMBD]),
        ("ffn_gate_shexp.weight", vec![EMBD, FEED]),
        ("ffn_down_shexp.weight", vec![FEED, EMBD]),
        ("ffn_up_shexp.weight", vec![EMBD, FEED]),
    ]
}
