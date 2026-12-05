use super::{Checkpoint, Encoding, FileFixture, inference};
use inference_core::{GenerationEvent, GenerationOptions, Model, SamplingOptions, StreamEvent};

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
        .arg("run")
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
        ("chat", vec!["--temperature", "inf"]),
        ("chat", vec!["--top-p", "0"]),
    ] {
        let mut command = inference();
        command.arg(mode).arg("not-opened.gguf");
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
        .args(["run", "not-opened.gguf", "A", "--system", "Guide"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("Unknown generation option"));
}

#[test]
fn chat_without_a_verified_template_fails_explicitly() {
    let file = FileFixture::write(&Checkpoint::new(Encoding::F32, None).bytes());
    let output = inference().arg("chat").arg(file.path()).output().unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("no verified text chat template"));
    assert!(output.stdout.is_empty());
}

#[test]
fn help_describes_chat_and_keeps_raw_run_explicit() {
    let output = inference().arg("--help").output().unwrap();
    assert!(output.status.success());
    let help = String::from_utf8(output.stdout).unwrap();
    assert!(help.contains("inference chat <model.gguf>"));
    assert!(help.contains("without a chat template"));
}
