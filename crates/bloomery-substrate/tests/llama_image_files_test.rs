//! Images that llama.cpp writes to a file and reads from it layer by layer,
//! on the real backend and a tiny model of noise (CPU, no download).
#![cfg(feature = "llama")]

#[path = "common/tiny_model.rs"]
mod tiny_model;

use bloomery_substrate::{llama::LlamaSubstrate, Substrate};
use tiny_model::{tiny_model, Kind};

/// One test, because the backend starts once in a process.
#[test]
fn a_streamed_image_holds_the_same_and_a_broken_one_is_turned_away() {
    let file = tiny_model("image-files", Kind::Plain, 1);
    let dir = std::env::temp_dir().join(format!("bloomery-image-files-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut s = LlamaSubstrate::new().unwrap();
    let m = s.load_model(&file, 0).unwrap();
    let from = s.create_context(m, 512).unwrap();
    s.infer(from, "What is the capital of France?", 8, None)
        .unwrap();
    let held = s.save_state(from).unwrap();

    let streamed = dir.join("streamed");
    let len = s.stream_state_to(from, &streamed).unwrap().unwrap();
    assert_eq!(streamed.metadata().unwrap().len(), len);
    let plain = dir.join("plain");
    std::fs::write(&plain, &held).unwrap();
    for path in [&streamed, &plain] {
        let to = s.create_context(m, 512).unwrap();
        s.load_state_from(to, path).unwrap();
        assert!(s.save_state(to).unwrap() == held, "{}", path.display());
        let tokens = s.context_tokens(from).unwrap();
        s.adopt_tokens(to, &tokens).unwrap();
        s.destroy_context(to).unwrap();
    }

    let whole = std::fs::read(&streamed).unwrap();
    for cut in [0, 3, 10, 200, whole.len() - 1] {
        std::fs::write(&streamed, &whole[..cut]).unwrap();
        let to = s.create_context(m, 512).unwrap();
        let why = s.load_state_from(to, &streamed).unwrap_err();
        assert!(
            format!("{why:?}").contains("size mismatch"),
            "{cut}: {why:?}"
        );
        s.destroy_context(to).unwrap();
    }

    let nowhere = dir.join("not-mounted").join("image");
    assert!(s.stream_state_to(from, &nowhere).is_err());
    assert!(!nowhere.parent().unwrap().exists());
    assert!(
        s.save_state(from).unwrap() == held,
        "the context is as it was"
    );
    std::fs::remove_dir_all(dir).unwrap();
    std::fs::remove_file(file).unwrap();
}
