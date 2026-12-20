use std::{
    fs,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicUsize, Ordering},
};

fn inference() -> Command {
    Command::new(env!("CARGO_BIN_EXE_inference"))
}

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "inference-r6-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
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

struct Live(Child);
impl Drop for Live {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn launch(config: &Path) -> (Live, String) {
    let mut child = Live(
        inference()
            .arg("--config")
            .arg(config)
            .arg("serve")
            .stdout(Stdio::piped())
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

#[cfg(unix)]
fn link_dir(target: &Path, link: &Path) {
    std::os::unix::fs::symlink(target, link).unwrap();
}

#[cfg(windows)]
fn link_dir(target: &Path, link: &Path) {
    let out = Command::new("cmd")
        .args(["/C", "mklink", "/J"])
        .arg(link)
        .arg(target)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "mklink /J failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn run_cmd(config: &Path, url: &str, args: &[&str]) -> std::process::Output {
    inference()
        .arg("--config")
        .arg(config)
        .args(args)
        .args(["--endpoint", url])
        .output()
        .unwrap()
}

#[test]
fn r6a_root_level_split_gguf_in_space_and_non_ascii_root_persists_and_verifies() {
    let fixture = Fixture::new();
    let base = fixture.0.join("operator café");
    let config = base.join("inference.jsonc");
    assert!(
        inference()
            .arg("--config")
            .arg(&config)
            .args(["config", "init"])
            .status()
            .unwrap()
            .success()
    );
    let root = base.join("weights dir");
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("shard-00001-of-00002.gguf"), b"abc").unwrap();
    fs::write(root.join("shard-00002-of-00002.gguf"), b"def").unwrap();
    fs::write(
        &config,
        "{\n\"version\":1,\"listen\":\"127.0.0.1:0\",\"model_root\":\"weights dir\",\"models\":[]\n}\n",
    )
    .unwrap();
    let (service, url) = launch(&config);
    let add = run_cmd(
        &config,
        &url,
        &["models", "add", "root_split", "shard-00001-of-00002.gguf"],
    );
    assert!(
        add.status.success(),
        "{}",
        String::from_utf8_lossy(&add.stderr)
    );
    let ver1 = run_cmd(&config, &url, &["models", "verify", "root_split"]);
    assert!(
        ver1.status.success(),
        "verify before restart failed: {}",
        String::from_utf8_lossy(&ver1.stderr)
    );
    drop(service);
    let (_service, url) = launch(&config);
    let ver2 = run_cmd(&config, &url, &["models", "verify", "root_split"]);
    assert!(
        ver2.status.success(),
        "verify after restart failed: {}",
        String::from_utf8_lossy(&ver2.stderr)
    );
    fs::write(root.join("shard-00002-of-00002.gguf"), b"tampered").unwrap();
    let ver_bad = run_cmd(&config, &url, &["models", "verify", "root_split"]);
    assert!(!ver_bad.status.success());
    assert!(String::from_utf8_lossy(&ver_bad.stderr).contains("SHA-256 mismatch"));
}

#[test]
fn r6b_verify_rejects_in_root_intermediate_and_outside_dir_link_replacements() {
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
    let nested = root.join("nested");
    let dir_model = root.join("dir_model");
    let mid_child = root.join("parent/child");
    fs::create_dir_all(&nested).unwrap();
    fs::create_dir_all(&dir_model).unwrap();
    fs::create_dir_all(&mid_child).unwrap();
    fs::write(nested.join("m-00001-of-00002.gguf"), b"abc").unwrap();
    fs::write(nested.join("m-00002-of-00002.gguf"), b"def").unwrap();
    fs::write(dir_model.join("a.gguf"), b"abc").unwrap();
    fs::write(dir_model.join("config.json"), b"{}").unwrap();
    fs::write(mid_child.join("leaf.gguf"), b"abc").unwrap();
    fs::write(
        &config,
        "{\n\"version\":1,\"listen\":\"127.0.0.1:0\",\"models\":[]\n}\n",
    )
    .unwrap();
    let (_service, url) = launch(&config);
    assert!(
        run_cmd(
            &config,
            &url,
            &["models", "add", "split", "nested/m-00001-of-00002.gguf"],
        )
        .status
        .success()
    );
    assert!(
        run_cmd(&config, &url, &["models", "add", "dirm", "dir_model"])
            .status
            .success()
    );
    assert!(
        run_cmd(
            &config,
            &url,
            &["models", "add", "mid", "parent/child/leaf.gguf"],
        )
        .status
        .success()
    );
    let catalog_before = fs::read_to_string(&config).unwrap();

    // 1. In-root directory link replacement with identical bytes.
    let alt_nested = root.join("alt_nested");
    fs::create_dir_all(&alt_nested).unwrap();
    fs::write(alt_nested.join("m-00001-of-00002.gguf"), b"abc").unwrap();
    fs::write(alt_nested.join("m-00002-of-00002.gguf"), b"def").unwrap();
    fs::remove_dir_all(&nested).unwrap();
    link_dir(&alt_nested, &nested);
    assert!(
        !run_cmd(&config, &url, &["models", "verify", "split"])
            .status
            .success(),
        "in-root dir link bypassed verify"
    );

    // 2. Intermediate directory link replacement inside root with identical bytes.
    let alt_parent_child = root.join("alt_parent/child");
    fs::create_dir_all(&alt_parent_child).unwrap();
    fs::write(alt_parent_child.join("leaf.gguf"), b"abc").unwrap();
    fs::remove_dir_all(root.join("parent")).unwrap();
    link_dir(&root.join("alt_parent"), &root.join("parent"));
    assert!(
        !run_cmd(&config, &url, &["models", "verify", "mid"])
            .status
            .success(),
        "intermediate dir link bypassed verify"
    );

    // 3. Outside-root sibling disposable directory target with identical bytes.
    let outside = fixture.0.join("sibling_outside");
    fs::create_dir_all(&outside).unwrap();
    fs::write(outside.join("a.gguf"), b"abc").unwrap();
    fs::write(outside.join("config.json"), b"{}").unwrap();
    fs::remove_dir_all(&dir_model).unwrap();
    link_dir(&outside, &dir_model);
    assert!(
        !run_cmd(&config, &url, &["models", "verify", "dirm"])
            .status
            .success(),
        "outside-root dir link bypassed verify"
    );

    assert_eq!(fs::read_to_string(&config).unwrap(), catalog_before);
    assert_eq!(
        fs::read(alt_nested.join("m-00001-of-00002.gguf")).unwrap(),
        b"abc"
    );
    assert_eq!(fs::read(outside.join("a.gguf")).unwrap(), b"abc");
}

#[cfg(unix)]
#[test]
fn r6b_verify_rejects_in_root_and_outside_direct_file_symlink_replacements() {
    use std::os::unix::fs::symlink;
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
    fs::write(root.join("one.gguf"), b"abc").unwrap();
    fs::write(root.join("two.gguf"), b"abc").unwrap();
    fs::write(
        &config,
        "{\n\"version\":1,\"listen\":\"127.0.0.1:0\",\"models\":[]\n}\n",
    )
    .unwrap();
    let (_service, url) = launch(&config);
    assert!(
        run_cmd(&config, &url, &["models", "add", "one", "one.gguf"])
            .status
            .success()
    );
    assert!(
        run_cmd(&config, &url, &["models", "add", "two", "two.gguf"])
            .status
            .success()
    );
    let catalog_before = fs::read_to_string(&config).unwrap();

    let alt = root.join("alt");
    fs::create_dir_all(&alt).unwrap();
    fs::write(alt.join("one.gguf"), b"abc").unwrap();
    fs::remove_file(root.join("one.gguf")).unwrap();
    symlink(alt.join("one.gguf"), root.join("one.gguf")).unwrap();
    assert!(
        !run_cmd(&config, &url, &["models", "verify", "one"])
            .status
            .success(),
        "in-root file symlink bypassed verify"
    );

    let outside = fixture.0.join("sibling_file");
    fs::create_dir_all(&outside).unwrap();
    fs::write(outside.join("two.gguf"), b"abc").unwrap();
    fs::remove_file(root.join("two.gguf")).unwrap();
    symlink(outside.join("two.gguf"), root.join("two.gguf")).unwrap();
    assert!(
        !run_cmd(&config, &url, &["models", "verify", "two"])
            .status
            .success(),
        "outside-root file symlink bypassed verify"
    );

    assert_eq!(fs::read_to_string(&config).unwrap(), catalog_before);
    assert_eq!(fs::read(alt.join("one.gguf")).unwrap(), b"abc");
    assert_eq!(fs::read(outside.join("two.gguf")).unwrap(), b"abc");
}
