use super::*;

#[test]
fn comments_inside_strings_and_defaults_are_distinct() {
    let path = Path::new("/tmp/inference/inference.jsonc");
    let raw = r#"{
      "version": 1,
      "model_root": "weights", // path
      "defaults": {"context": 2048, "temperature": 0.25},
      "models": [{"id":"a", "path":"weights/a//b.gguf", "context":4096}]
    }"#;
    let settings = Settings::parse(path, raw).unwrap();
    assert_eq!(settings.models[0].context, Some(4096));
    assert_eq!(settings.models[0].generation.sampling.temperature, 0.25);
    assert!(
        settings.models[0]
            .path
            .to_string_lossy()
            .contains("a//b.gguf")
    );
}

#[test]
fn unknown_and_duplicate_keys_fail() {
    let path = Path::new("/tmp/inference/inference.jsonc");
    for raw in [
        r#"{"version":1,"version":1}"#,
        r#"{"version":1,"limits":{"unknown":4}}"#,
        r#"{"version":1,"models":[{"id":"a","path":"weights/a"},{"id":"a","path":"weights/b"}]}"#,
    ] {
        assert!(Settings::parse(path, raw).is_err(), "accepted {raw}");
    }
}

#[test]
fn explicit_packed_kernel_and_threads_keep_strict_profile() {
    let path = Path::new("/tmp/inference/inference.jsonc");
    let settings = Settings::parse(
        path,
        r#"{"version":1,"device":"cpu","profile":"strict","kernel":"avx2-packed","threads":2}"#,
    )
    .unwrap();
    let cpu = settings.cpu_config.unwrap();
    assert_eq!(cpu.kernel, CpuKernel::Avx2Packed);
    assert_eq!(cpu.threads, 2);
}
