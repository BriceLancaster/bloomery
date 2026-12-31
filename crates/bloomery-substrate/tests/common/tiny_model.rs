//! A llama.cpp model small enough to write out here, so that the real engine
//! runs in a test without a download or a GPU. Its weights are noise: it
//! answers with nonsense, always the same.

use std::path::PathBuf;

const EMBD: usize = 32;
const FEED: usize = 32;

/// The space, which this kind of vocabulary writes as another character, and
/// pieces of more than one character, as a real vocabulary has them.
const PIECES: &[&str] = &[
    "{\"", "\":", "\",", "\"}", "},", "[{", "true", "name", "10", " ", "  ",
];

#[derive(Default)]
struct Gguf {
    head: Vec<u8>,
    keys: u64,
    tensors: Vec<(&'static str, Vec<usize>)>,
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

/// Writes the model to a file of its own and says where it is.
pub fn tiny_model(name: &str) -> PathBuf {
    let mut g = Gguf::default();
    g.string("general.architecture", "llama");
    g.number("llama.context_length", 2048);
    g.number("llama.embedding_length", EMBD as u32);
    g.number("llama.block_count", 1);
    g.number("llama.feed_forward_length", FEED as u32);
    g.number("llama.attention.head_count", 2);
    g.fraction("llama.attention.layer_norm_rms_epsilon", 1e-5);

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

    g.tensors = vec![
        ("token_embd.weight", vec![EMBD, vocab.len()]),
        ("blk.0.attn_norm.weight", vec![EMBD]),
        ("blk.0.attn_q.weight", vec![EMBD, EMBD]),
        ("blk.0.attn_k.weight", vec![EMBD, EMBD]),
        ("blk.0.attn_v.weight", vec![EMBD, EMBD]),
        ("blk.0.attn_output.weight", vec![EMBD, EMBD]),
        ("blk.0.ffn_norm.weight", vec![EMBD]),
        ("blk.0.ffn_gate.weight", vec![EMBD, FEED]),
        ("blk.0.ffn_down.weight", vec![FEED, EMBD]),
        ("blk.0.ffn_up.weight", vec![EMBD, FEED]),
        ("output_norm.weight", vec![EMBD]),
        ("output.weight", vec![EMBD, vocab.len()]),
    ];

    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend((g.tensors.len() as u64).to_le_bytes());
    out.extend(g.keys.to_le_bytes());
    out.extend(&g.head);
    let mut weights = Vec::new();
    let mut noise = 1u32;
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
