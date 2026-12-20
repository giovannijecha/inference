#[allow(dead_code)]
#[path = "../../crates/engine/tests/support/mod.rs"]
mod common;
use common::{AB, Checkpoint, Encoding, FileFixture};
use inference_engine::{GenerationEvent, GenerationOptions, Model, SamplingOptions, StreamEvent};
use std::process::Command;

fn inference() -> Command {
    Command::new(env!("CARGO_BIN_EXE_run"))
}

#[test]
fn cli_tokenizes_and_runs_a_generated_q8_checkpoint() {
    let file = FileFixture::write(&Checkpoint::new(Encoding::Q8, Some(u32::from(b'!'))).bytes());
    let ids = Command::new(env!("CARGO_BIN_EXE_tokenize"))
        .arg(file.path())
        .arg("ab à")
        .output()
        .unwrap();
    assert!(
        ids.status.success(),
        "{}",
        String::from_utf8_lossy(&ids.stderr)
    );
    assert_eq!(
        String::from_utf8(ids.stdout).unwrap().trim(),
        format!("[{AB}, 32, 195, 160]")
    );

    let run = |context: &str| {
        inference()
            .arg(file.path())
            .args(["A", "--max-new-tokens", "1", "--context", context])
            .output()
            .unwrap()
    };
    let output = run("2");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(output.stdout, b"!");
    let output = run("1");
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    assert!(
        String::from_utf8(output.stderr)
            .unwrap()
            .contains("exceed context")
    );
}

fn sampled() -> GenerationOptions {
    GenerationOptions {
        max_new_tokens: 6,
        sampling: SamplingOptions {
            temperature: 0.8,
            top_k: 8,
            top_p: 0.9,
            seed: 19,
        },
    }
}

#[test]
fn sampled_raw_cli_matches_the_api_with_the_same_seed() {
    let file = FileFixture::write(&Checkpoint::new(Encoding::Q8, None).bytes());
    let model = Model::load(file.path()).unwrap();
    let expected = model.generate_with("AB", sampled(), 10).unwrap();
    let output = inference()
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
fn raw_stream_chunks_and_ids_match_nonstream_generation() {
    let file = FileFixture::write(&Checkpoint::new(Encoding::F32, None).bytes());
    let model = Model::load(file.path()).unwrap();
    let expected = model.generate_with("AB", sampled(), 10).unwrap();
    let mut ids = Vec::new();
    let mut chunks = String::new();
    let actual = model
        .generate_stream("AB", sampled(), 10, |event| {
            match event {
                StreamEvent::Generation(GenerationEvent::Token(id)) => ids.push(id),
                StreamEvent::Text(chunk) => chunks.push_str(chunk),
                _ => (),
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(ids, actual.tokens);
    assert_eq!(chunks, actual.text);
    assert_eq!(actual.tokens, expected.tokens);
    assert_eq!(actual.text, expected.text);
    assert_eq!(actual.stop_reason, expected.stop_reason);
}

#[test]
fn invalid_and_duplicate_sampling_flags_fail_before_model_open() {
    for (mode, flags) in [
        ("run", vec!["--temperature", "-1"]),
        ("run", vec!["--temperature", "NaN"]),
        ("run", vec!["--top-p", "0"]),
        ("run", vec!["--top-p", "1.1"]),
        ("run", vec!["--top-k", "bad"]),
        ("run", vec!["--seed", "-1"]),
        ("run", vec!["--seed", "1", "--seed", "2"]),
    ] {
        let mut command = inference();
        command.arg("not-opened.gguf");
        if mode == "run" {
            command.arg("A");
        }
        let output = command.args(flags).output().unwrap();
        assert_eq!(
            output.status.code(),
            Some(2),
            "{mode}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let message = String::from_utf8_lossy(&output.stderr);
        assert!(message.contains("--help"), "{mode}: {message}");
        assert!(!message.contains("model I/O"), "{mode}: {message}");
    }
}

#[test]
fn system_is_not_a_raw_run_option() {
    let output = inference()
        .args(["not-opened.gguf", "A", "--system", "Guide"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("Unknown generation option"));
}

#[cfg(feature = "cuda")]
#[test]
fn rejects_unsupported_cuda_model_before_device_open() {
    let mut checkpoint = Checkpoint::new(Encoding::Q8, None);
    checkpoint.set_architecture("unverified_test_architecture");
    let file = FileFixture::write(&checkpoint.bytes());
    let output = inference()
        .arg(file.path())
        .args(["A", "--device", "cuda", "--max-new-tokens", "1"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("architecture"));
}
