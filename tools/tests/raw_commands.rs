#[allow(dead_code)]
#[path = "../../crates/engine/tests/support/mod.rs"]
mod support;

use inference_engine::{GenerationOptions, Model, SamplingOptions};
use std::process::Command;
use support::{Checkpoint, Encoding, FileFixture};

#[test]
fn tokenize_prints_raw_ids() {
    let file = FileFixture::write(&Checkpoint::new(Encoding::Q8, None).bytes());
    let expected = Model::load(file.path())
        .unwrap()
        .tokenizer()
        .encode("ab à")
        .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_tokenize"))
        .arg(file.path())
        .arg("ab à")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        String::from_utf8(output.stdout).unwrap().trim(),
        format!("{expected:?}")
    );
}

#[test]
fn sampled_raw_run_matches_engine() {
    let file = FileFixture::write(&Checkpoint::new(Encoding::Q8, None).bytes());
    let options = GenerationOptions {
        max_new_tokens: 6,
        sampling: SamplingOptions {
            temperature: 0.8,
            top_k: 8,
            top_p: 0.9,
            seed: 19,
        },
    };
    let expected = Model::load(file.path())
        .unwrap()
        .generate_with("AB", options, 10)
        .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_run"))
        .arg(file.path())
        .args([
            "AB",
            "--max-new-tokens",
            "6",
            "--context",
            "10",
            "--temperature",
            "0.8",
            "--top-k",
            "8",
            "--top-p",
            "0.9",
            "--seed",
            "19",
            "--profile",
            "strict",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(output.stdout, expected.text.as_bytes());
}

#[test]
fn raw_run_rejects_bad_flags_before_model_open() {
    for flags in [
        &["--temperature", "NaN"][..],
        &["--top-p", "0"],
        &["--seed", "-1"],
        &["--seed", "1", "--seed", "2"],
        &["--system", "Guide"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_run"))
            .args(["not-opened.gguf", "A"])
            .args(flags)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2), "{flags:?}");
        assert!(!String::from_utf8_lossy(&output.stderr).contains("model I/O"));
    }
}
