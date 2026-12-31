//! What a caller can ask of one [`Substrate::infer_with`] beyond the prompt:
//! how long, where to end, who hears the text as it is made, and who may
//! stop it.
//!
//! [`Substrate::infer_with`]: crate::Substrate::infer_with

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Asks a running generation to end. Clones share one flag, so whoever
/// notices that nobody wants the reply can say so from another thread.
#[derive(Debug, Clone, Default)]
pub struct StopFlag(Arc<AtomicBool>);

impl StopFlag {
    pub fn new() -> Self {
        Self::default()
    }

    /// Cannot be taken back: a flag belongs to one request.
    pub fn stop(&self) {
        self.0.store(true, Ordering::Release);
    }

    pub fn is_stopped(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

/// How the next token is chosen. The default is the likeliest one every time.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Sampling {
    /// 0 always takes the likeliest token.
    pub temperature: f64,
    pub top_p: Option<f64>,
    pub top_k: Option<i64>,
    pub min_p: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub repetition_penalty: Option<f64>,
    pub seed: Option<i64>,
}

/// The options of one generation.
pub struct InferOptions<'a> {
    pub max_tokens: u32,
    /// A literal stop string; see [`crate::Substrate::infer_with`].
    pub stop: Option<&'a str>,
    /// `None` is [`Sampling::default`]. Only a backend whose
    /// [`crate::Substrate::samples`] says so applies any other.
    pub sampling: Option<&'a Sampling>,
    /// Holds the reply to a grammar from [`crate::Substrate::json_grammar`],
    /// the one exception to design law 3: only for a `/v1` client that asked
    /// for JSON, never for a task, a gate or a probe. A grammar the engine
    /// cannot use is a [`crate::SubstrateError::Grammar`], and the context is
    /// as it was.
    pub grammar: Option<&'a str>,
    /// Hears each piece of the reply as it is made. The pieces of a finished
    /// generation, joined, are exactly [`crate::Reply::text`]. A backend that
    /// gets its reply whole gives it in one piece.
    pub on_text: Option<&'a mut dyn FnMut(&str)>,
    /// Ends the generation early with [`crate::SubstrateError::Stopped`].
    pub stop_flag: Option<&'a StopFlag>,
    /// Replaces the prompt when the context stands in a reply that nothing
    /// ended. llama.cpp never feeds a reply its end token, so without this a
    /// chat would go on inside the model's own last reply.
    pub after_reply: Option<&'a str>,
    /// The prompt is a chat in plain words, because the model's own format is
    /// not known. A reply without a word then means that the model saw no
    /// question: it is undone, and is a [`crate::SubstrateError::NoReply`].
    pub plain_chat: bool,
    /// The prompt takes the place of all that the context holds after its
    /// first this many tokens, and what both begin with is not read again.
    /// `Some(0)` for a prompt that is a whole conversation. `None` adds the
    /// prompt to the end. Only for a backend whose
    /// [`crate::Substrate::can_replace`] says so.
    ///
    /// Such a turn, when it is not finished, leaves what stood before the
    /// replaced part, and of that part at most what the prompt repeats.
    pub replaces_from: Option<usize>,
    /// Told how many tokens of the prompt did not have to be read. `None`
    /// in it is a backend that did not say.
    pub reused: Option<&'a Cell<Option<u32>>>,
}

impl<'a> InferOptions<'a> {
    /// Up to `max_tokens`, with nobody listening and nothing to end it early.
    pub fn new(max_tokens: u32) -> Self {
        Self {
            max_tokens,
            stop: None,
            sampling: None,
            grammar: None,
            on_text: None,
            stop_flag: None,
            after_reply: None,
            plain_chat: false,
            replaces_from: None,
            reused: None,
        }
    }

    pub fn with_stop(mut self, stop: Option<&'a str>) -> Self {
        self.stop = stop;
        self
    }

    pub fn with_stop_flag(mut self, flag: &'a StopFlag) -> Self {
        self.stop_flag = Some(flag);
        self
    }

    /// Says how many tokens of the prompt were in the context already.
    pub fn say_reused(&self, tokens: usize) {
        if let Some(reused) = self.reused {
            reused.set(u32::try_from(tokens).ok());
        }
    }

    /// Whether the reply is no longer wanted.
    pub fn is_stopped(&self) -> bool {
        self.stop_flag.is_some_and(StopFlag::is_stopped)
    }

    /// Passes `text` on to whoever listens. An empty piece says nothing.
    pub fn say(&mut self, text: &str) {
        if let Some(on_text) = self.on_text.as_mut().filter(|_| !text.is_empty()) {
            on_text(text);
        }
    }
}

/// Cuts a growing byte buffer into pieces of whole characters.
///
/// A token can end in the middle of a character, and a byte-fallback token
/// can be no part of one at all. Joined, the pieces are what
/// `String::from_utf8_lossy` makes of the whole buffer.
#[derive(Default)]
#[cfg_attr(not(feature = "llama"), allow(dead_code))]
pub(crate) struct TextPieces {
    taken: usize,
}

#[cfg_attr(not(feature = "llama"), allow(dead_code))]
impl TextPieces {
    /// What `bytes` holds beyond the pieces already taken, except a last
    /// character that is still incomplete.
    pub(crate) fn next(&mut self, bytes: &[u8]) -> String {
        let mut piece = String::new();
        while self.taken < bytes.len() {
            let rest = &bytes[self.taken..];
            let (valid, bad) = match std::str::from_utf8(rest) {
                Ok(all) => (all.len(), Some(0)),
                Err(e) => (e.valid_up_to(), e.error_len()),
            };
            piece.push_str(&String::from_utf8_lossy(&rest[..valid]));
            self.taken += valid;
            match bad {
                Some(0) => {}
                Some(n) => {
                    piece.push(char::REPLACEMENT_CHARACTER);
                    self.taken += n;
                }
                None => break,
            }
        }
        piece
    }

    /// The rest of `bytes`, once nothing more is coming.
    pub(crate) fn last(&mut self, bytes: &[u8]) -> String {
        let mut piece = self.next(bytes);
        if self.taken < bytes.len() {
            piece.push(char::REPLACEMENT_CHARACTER);
            self.taken = bytes.len();
        }
        piece
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clone_stops_the_same_generation() {
        let flag = StopFlag::new();
        let mut opts = InferOptions::new(8);
        assert!(!opts.is_stopped(), "no flag, no stop");
        opts.stop_flag = Some(&flag);
        assert!(!opts.is_stopped());
        flag.clone().stop();
        assert!(opts.is_stopped());
    }

    #[test]
    fn pieces_hold_back_half_a_character_and_join_to_the_whole() {
        for whole in [
            "Zoë: 日本 🌸".as_bytes(),
            b"a\x80b\xff\xe6\x97c",
            b"cut \xf0\x9f\x8c",
            b"",
        ] {
            for step in 1..=whole.len().max(1) {
                let mut pieces = TextPieces::default();
                let mut joined = String::new();
                for end in (0..whole.len()).step_by(step) {
                    joined.push_str(&pieces.next(&whole[..end]));
                }
                joined.push_str(&pieces.last(whole));
                assert_eq!(joined, String::from_utf8_lossy(whole), "step {step}");
            }
        }
        let mut pieces = TextPieces::default();
        assert_eq!(pieces.next(&"é".as_bytes()[..1]), "");
        assert_eq!(pieces.next("é".as_bytes()), "é");
    }
}
