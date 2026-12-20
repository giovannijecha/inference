use std::{fs, path::PathBuf, process::Command};

fn inference() -> Command {
    Command::new(env!("CARGO_BIN_EXE_inference"))
}

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "inference-control-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        Self(path)
    }
    fn config(&self) -> PathBuf {
        self.0.join("inference.jsonc")
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn help_and_version_describe_product_commands() {
    let output = inference().arg("--help").output().unwrap();
    assert!(output.status.success());
    let help = String::from_utf8(output.stdout).unwrap();
    for command in [
        "config init",
        "models pull",
        "models load",
        "cache clear",
        "install --user",
    ] {
        assert!(help.contains(command));
    }
    for retired in ["run", "tokenize", "chat"] {
        assert!(!help.contains(&format!("  {retired} ")));
    }
    let output = inference().arg("--version").output().unwrap();
    assert!(output.status.success());
    assert_eq!(
        String::from_utf8(output.stdout).unwrap().trim(),
        format!("inference {}", inference_engine::VERSION)
    );
}

#[test]
fn init_creates_private_config_and_token_without_overwriting() {
    let fixture = Fixture::new();
    let path = fixture.config();
    let output = inference()
        .args(["--config", path.to_str().unwrap(), "config", "init"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let token = fs::read_to_string(fixture.0.join("private/admin.token")).unwrap();
    let inference_token = fs::read_to_string(fixture.0.join("private/inference.token")).unwrap();
    assert_eq!(token.trim().len(), 64);
    assert_eq!(inference_token.trim().len(), 64);
    assert_ne!(token, inference_token);
    assert!(token.trim().bytes().all(|c| c.is_ascii_hexdigit()));
    let output = inference()
        .args([
            "--config",
            path.to_str().unwrap(),
            "config",
            "check",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        String::from_utf8(output.stdout).unwrap().trim(),
        "{\"valid\":true}"
    );
    let output = inference()
        .args(["--config", path.to_str().unwrap(), "config", "init"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert_eq!(
        fs::read_to_string(fixture.0.join("private/admin.token")).unwrap(),
        token
    );
    assert_eq!(
        fs::read_to_string(fixture.0.join("private/inference.token")).unwrap(),
        inference_token
    );
}

#[test]
fn check_rejects_unknown_and_duplicate_settings_fields() {
    let fixture = Fixture::new();
    fs::create_dir_all(&fixture.0).unwrap();
    let path = fixture.config();
    for body in [
        "{\"version\":1,\"surprise\":true}",
        "{\"version\":1,\"version\":1}",
        "{\"version\":1,\"models\":[{\"id\":\"x\",\"path\":\"../escape.gguf\"}]}",
    ] {
        fs::write(&path, body).unwrap();
        let output = inference()
            .args(["--config", path.to_str().unwrap(), "config", "check"])
            .output()
            .unwrap();
        assert!(!output.status.success(), "accepted {body}");
    }
}

#[test]
fn service_commands_validate_before_connecting() {
    let fixture = Fixture::new();
    let path = fixture.config();
    assert!(
        inference()
            .args(["--config", path.to_str().unwrap(), "config", "init"])
            .output()
            .unwrap()
            .status
            .success()
    );
    for args in [
        vec!["models", "pull", "x", "owner/repo", "--revision", "commit"],
        vec!["cache", "clear", "--all"],
        vec!["models", "add", "x"],
    ] {
        let output = inference()
            .args(["--config", path.to_str().unwrap()])
            .args(args)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2));
    }
}

#[test]
fn relative_config_basename_does_not_change_parent_directory() {
    let fixture = Fixture::new();
    fs::create_dir_all(&fixture.0).unwrap();
    let output = inference()
        .current_dir(&fixture.0)
        .args(["--config", "inference.jsonc", "config", "init"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let output = inference()
        .current_dir(&fixture.0)
        .args(["--config", "inference.jsonc", "config", "check"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

struct Live(std::process::Child);
impl Drop for Live {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn launch(config: &std::path::Path) -> (Live, String) {
    use std::io::{BufRead, BufReader};
    let mut child = Live(
        inference()
            .arg("--config")
            .arg(config)
            .arg("serve")
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut line = String::new();
    BufReader::new(child.0.stdout.take().unwrap())
        .read_line(&mut line)
        .unwrap();
    let address = line
        .trim()
        .strip_prefix("Inference ready at ")
        .expect("service address");
    assert!(address.starts_with("http://127.0.0.1:"));
    (child, address.into())
}

#[test]
fn empty_registry_round_trips_management_and_requires_admin_credentials() {
    let fixture = Fixture::new();
    let config = fixture.config();
    assert!(
        inference()
            .arg("--config")
            .arg(&config)
            .args(["config", "init"])
            .status()
            .unwrap()
            .success()
    );
    let root = fixture.0.join("weights");
    fs::create_dir_all(&root).unwrap();
    let path = root.join("local.gguf");
    fs::write(&path, b"abc").unwrap();
    fs::write(
        &config,
        "{\n// kept on edit\n\"version\":1,\"listen\":\"127.0.0.1:0\",\"models\":[]\n}",
    )
    .unwrap();
    let (service, url) = launch(&config);
    let command = |args: &[&str], url: &str, success: bool| {
        let result = inference()
            .arg("--config")
            .arg(&config)
            .args(args)
            .args(["--endpoint", url])
            .output()
            .unwrap();
        assert_eq!(
            result.status.success(),
            success,
            "{args:?} {}",
            String::from_utf8_lossy(&result.stderr)
        );
        String::from_utf8(result.stdout).unwrap()
    };
    let token = fixture.0.join("private/inference.token");
    command(
        &["status", "--token-file", token.to_str().unwrap()],
        &url,
        false,
    );
    command(&["cache", "limit", "7"], &url, true);
    let record = command(&["models", "add", "local", "local.gguf"], &url, true);
    assert!(record.contains("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
    command(&["models", "verify", "local"], &url, true);
    // Registration does not interpret untrusted weights until a load.
    command(&["models", "load", "local"], &url, false);
    drop(service);
    let (_service, url) = launch(&config);
    assert!(command(&["models", "list", "--json"], &url, true).contains("\"local\""));
    assert!(command(&["cache", "status", "--json"], &url, true).contains("\"limit_mib\":7"));
    fs::write(&path, b"changed").unwrap();
    command(&["models", "verify", "local"], &url, false);
    command(&["models", "remove", "local"], &url, true);
    assert_eq!(fs::read(path).unwrap(), b"changed");
    let text = fs::read_to_string(&config).unwrap();
    assert!(text.contains("// kept on edit"));
    fs::write(&config, format!("{text}\n// external edit")).unwrap();
    command(&["cache", "limit", "5"], &url, false);
    assert!(
        fs::read_to_string(config)
            .unwrap()
            .ends_with("// external edit")
    );
}
