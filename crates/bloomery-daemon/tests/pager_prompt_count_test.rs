//! The prompt pre-check counts with the model's tokenizer when the substrate
//! has one, and otherwise uses a floor that cannot refuse a prompt that fits.
//!
//! kvpress (Dec 25, 2026): with a 3-characters-per-token guess, prompts of
//! about 9,700 real tokens (5.2 characters each) were refused as 16,836
//! against a 16,384-token window.

use bloomery_daemon::pager::PagerError;
use bloomery_daemon::test_support::fake_pager_for_v1;

/// The fixture's `qwen` model has a 4,096-token window.
const WINDOW: u64 = 4096;

#[test]
fn a_prompt_that_fits_by_the_models_count_is_not_refused() {
    let (dir, pager) = fake_pager_for_v1();
    let mut p = pager.lock().unwrap();
    p.substrate_mut().set_token_count(Some(5));
    let a = p.create_agent("qwen", 50, None, 1_000_000).unwrap();
    assert_eq!(u64::from(a.window_tokens), WINDOW);
    // Load the model, so its tokenizer can be asked.
    p.infer(&a.id, "hi", 16, None).unwrap();

    // 15,000 bytes: 5,000 tokens at the old 3 bytes per token, which would
    // have been refused; 3,000 at this model's 5, which fits.
    let prompt = "abcde".repeat(3_000);
    p.infer(&a.id, &prompt, 16, None)
        .expect("3,000 + 16 tokens fit a 4,096-token window");
    drop(p);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_prompt_too_large_by_the_models_count_is_refused_with_that_count() {
    let (dir, pager) = fake_pager_for_v1();
    let mut p = pager.lock().unwrap();
    p.substrate_mut().set_token_count(Some(5));
    let a = p.create_agent("qwen", 50, None, 1_000_000).unwrap();
    p.infer(&a.id, "hi", 16, None).unwrap();

    let prompt = "abcde".repeat(5_000); // 5,000 tokens by the model's count
    match p.infer(&a.id, &prompt, 16, None) {
        Err(PagerError::PromptTooLarge {
            needed_tokens,
            window_tokens,
        }) => {
            assert_eq!(needed_tokens, 5_016);
            assert_eq!(u64::from(window_tokens), WINDOW);
        }
        other => panic!("expected PromptTooLarge, got {other:?}"),
    }
    drop(p);
    let _ = std::fs::remove_dir_all(dir);
}

/// With no tokenizer the floor is 8 bytes per token: 30,000 bytes is 3,750,
/// which fits, where the old 3 bytes per token said 10,000.
#[test]
fn without_a_tokenizer_the_floor_does_not_refuse_ordinary_text() {
    let (dir, pager) = fake_pager_for_v1();
    let mut p = pager.lock().unwrap();
    let a = p.create_agent("qwen", 50, None, 1_000_000).unwrap();
    let prompt = "abcde".repeat(6_000);
    p.infer(&a.id, &prompt, 16, None)
        .expect("the pre-check leaves the exact check to the substrate");
    drop(p);
    let _ = std::fs::remove_dir_all(dir);
}
