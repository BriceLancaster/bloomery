//! How the next token is chosen, from the options of a request.

use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::data::LlamaTokenData;
use llama_cpp_2::token::data_array::LlamaTokenDataArray;
use llama_cpp_2::token::LlamaToken;

use crate::{InferOptions, Sampling, SubstrateError};

/// llama.cpp's own word for a seed of its choosing.
const ANY_SEED: u32 = u32::MAX;

/// Picks the tokens of one reply.
pub(super) struct Choice {
    sampler: LlamaSampler,
    grammar: Option<LlamaSampler>,
}

impl Choice {
    pub(super) fn new(model: &LlamaModel, opts: &InferOptions<'_>) -> Result<Self, SubstrateError> {
        let grammar = |text| {
            LlamaSampler::grammar(model, text, "root")
                .map_err(|e| SubstrateError::Grammar(format!("llama.cpp cannot use it: {e}")))
        };
        Ok(Self {
            sampler: sampler(opts.sampling, model.vocab().n_tokens(), opts.max_tokens),
            grammar: opts.grammar.map(grammar).transpose()?,
        })
    }

    /// The token after the one whose scores are in row `idx`.
    pub(super) fn next(
        &mut self,
        model: &LlamaModel,
        ctx: &LlamaContext<'_>,
        idx: i32,
    ) -> Result<LlamaToken, SubstrateError> {
        let Some(grammar) = &mut self.grammar else {
            return Ok(self.sampler.sample(ctx, idx));
        };
        let token = pick_within(&mut self.sampler, grammar, || ctx.token_data_array_ith(idx))
            .ok_or_else(|| SubstrateError::Infer("no token fits the grammar".to_string()))?;
        self.sampler.accept(token);
        // The end of the reply is no part of the grammar.
        if !model.vocab().is_eog(token) {
            grammar
                .try_accept(token)
                .map_err(|e| SubstrateError::Infer(format!("the grammar lost its place: {e}")))?;
        }
        Ok(token)
    }
}

/// What `sampler` chooses among the tokens that `grammar` lets through, or
/// `None` when it lets none through.
///
/// Its first choice nearly always fits, and asking the grammar about one token
/// is quick. Only when it does not is the grammar asked about all of them.
/// llama.cpp throws where it is told of a token that does not fit, so none
/// leaves here unchecked.
fn pick_within(
    sampler: &mut LlamaSampler,
    grammar: &mut LlamaSampler,
    scores: impl Fn() -> LlamaTokenDataArray,
) -> Option<LlamaToken> {
    let mut fits = |token| {
        let mut alone = LlamaTokenDataArray::new(vec![LlamaTokenData::new(token, 1.0, 0.0)], false);
        alone.apply_sampler(grammar);
        alone.data[0].logit().is_finite()
    };
    let mut all = scores();
    all.apply_sampler(sampler);
    if let Some(token) = all.selected_token().filter(|token| fits(*token)) {
        return Some(token);
    }
    let mut left = scores();
    left.apply_sampler(grammar);
    left.data.retain(|token| token.logit().is_finite());
    if left.data.is_empty() {
        return None;
    }
    left.apply_sampler(sampler);
    left.selected_token()
}

/// The likeliest token every time, or what `sampling` asks for: penalties
/// first, then the narrowing in the order llama.cpp's server uses, the
/// temperature, and the draw.
///
/// The penalties count the tokens of this reply and not the prompt's, so that
/// a long conversation does not wear out its own words. A reply has at most
/// `max_tokens` of them.
///
/// The same seed makes the same draws. Without one, no two replies share
/// theirs.
fn sampler(sampling: Option<&Sampling>, n_vocab: i32, max_tokens: u32) -> LlamaSampler {
    let Some(wanted) = sampling else {
        return LlamaSampler::greedy();
    };
    let or = |value: Option<f64>, none: f32| value.map_or(none, |v| v as f32);
    let mut chain = vec![LlamaSampler::penalties(
        n_vocab,
        i32::try_from(max_tokens).unwrap_or(i32::MAX),
        or(wanted.repetition_penalty, 1.0),
        or(wanted.frequency_penalty, 0.0),
        or(wanted.presence_penalty, 0.0),
    )];
    // Whatever is left to draw from, the likeliest is first.
    if wanted.temperature <= 0.0 {
        chain.push(LlamaSampler::greedy());
        return LlamaSampler::chain_simple(chain);
    }
    if let Some(k) = wanted.top_k {
        chain.push(LlamaSampler::top_k(i32::try_from(k).unwrap_or(i32::MAX)));
    }
    if let Some(p) = wanted.top_p {
        chain.push(LlamaSampler::top_p(p as f32, 1));
    }
    if let Some(p) = wanted.min_p {
        chain.push(LlamaSampler::min_p(p as f32, 1));
    }
    chain.push(LlamaSampler::temp(wanted.temperature as f32));
    // A seed wider than llama.cpp's keeps its low half.
    chain.push(LlamaSampler::dist(
        wanted.seed.map_or(ANY_SEED, |seed| seed as u32),
    ));
    LlamaSampler::chain_simple(chain)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Draws `n` tokens from five whose logits fall by one each, and tells
    /// the sampler of each as a reply does.
    fn draw(sampling: &Sampling, n: usize) -> Vec<i32> {
        let mut sampler = sampler(Some(sampling), 5, n as u32);
        let mut next = || {
            let logits = (0..5).map(|id| LlamaTokenData::new(LlamaToken(id), 5.0 - id as f32, 0.0));
            let mut from = LlamaTokenDataArray::from_iter(logits, false);
            sampler.apply(&mut from);
            let token = from.selected_token().expect("a token was chosen");
            sampler.accept(token);
            token.0
        };
        (0..n).map(|_| next()).collect()
    }

    fn at(temperature: f64, seed: i64) -> Sampling {
        Sampling {
            temperature,
            seed: Some(seed),
            ..Sampling::default()
        }
    }

    #[test]
    fn a_seed_fixes_the_draws_and_a_temperature_of_0_needs_none() {
        assert_eq!(draw(&Sampling::default(), 20), [0; 20]);
        let hot = draw(&at(2.0, 7), 50);
        assert_eq!(hot, draw(&at(2.0, 7), 50));
        assert_ne!(hot, draw(&at(2.0, 8), 50));
        assert!(hot.iter().any(|t| *t > 1), "{hot:?}");
        let unseeded = Sampling {
            temperature: 2.0,
            ..Sampling::default()
        };
        assert_ne!(draw(&unseeded, 50), draw(&unseeded, 50));
    }

    #[test]
    fn the_draw_is_narrowed_as_asked() {
        // Very hot, so that all five would come up without a limit.
        let widest = |change: fn(&mut Sampling)| {
            let mut sampling = at(50.0, 7);
            change(&mut sampling);
            draw(&sampling, 200).into_iter().max().unwrap()
        };
        assert_eq!(widest(|_| {}), 4);
        assert_eq!(widest(|s| s.top_k = Some(2)), 1);
        assert_eq!(widest(|s| s.top_k = Some(i64::MAX)), 4);
        // The shares are 0.64, 0.23, 0.09, 0.03 and 0.01 before the heat.
        assert_eq!(widest(|s| s.top_p = Some(0.8)), 1);
        assert_eq!(widest(|s| s.min_p = Some(0.1)), 2);
    }

    #[test]
    fn penalties_count_what_the_reply_has_said() {
        let with = |change: fn(&mut Sampling)| {
            let mut sampling = Sampling::default();
            change(&mut sampling);
            draw(&sampling, 5)
        };
        // Once said, a token stays 1.5 lower, however often.
        assert_eq!(with(|s| s.presence_penalty = Some(1.5)), [0, 1, 0, 0, 0]);
        // Lower by 1.5 each time.
        assert_eq!(with(|s| s.frequency_penalty = Some(1.5)), [0, 1, 0, 2, 1]);
        // A third of what it was, once.
        assert_eq!(with(|s| s.repetition_penalty = Some(3.0)), [0, 1, 2, 3, 0]);
    }
}
