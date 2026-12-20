use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    path::{Path, PathBuf},
    process::{Child, Command, Output, Stdio},
    sync::atomic::{AtomicUsize, Ordering},
    time::Duration,
};

fn inference() -> Command {
    Command::new(env!("CARGO_BIN_EXE_inference"))
}

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "inference-cfgpath-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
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

fn http_health(url: &str) {
    let addr = url.strip_prefix("http://").expect("http url");
    let mut stream = TcpStream::connect(addr).expect("connect health");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let req = format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).unwrap();
    let mut reply = String::new();
    stream.read_to_string(&mut reply).unwrap();
    assert!(reply.starts_with("HTTP/1.1 200"), "health failed: {reply}");
    assert!(reply.contains("\"status\":\"ok\""), "health body: {reply}");
}

fn launch(cwd: &Path, config: Option<&str>, env: Option<(&str, &Path)>) -> (Live, String) {
    let mut cmd = inference();
    cmd.current_dir(cwd);
    if let Some((k, v)) = env {
        cmd.env(k, v);
    }
    if let Some(cfg) = config {
        cmd.args(["--config", cfg]);
    }
    let mut child = Live(
        cmd.arg("serve")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut line = String::new();
    let n = BufReader::new(child.0.stdout.take().unwrap())
        .read_line(&mut line)
        .unwrap();
    if n == 0 {
        let mut err = String::new();
        if let Some(mut stderr) = child.0.stderr.take() {
            let _ = stderr.read_to_string(&mut err);
        }
        panic!(
            "serve exited before ready (cwd={}, cfg={config:?}): {err}",
            cwd.display()
        );
    }
    let address = line
        .trim()
        .strip_prefix("Inference ready at ")
        .unwrap_or_else(|| panic!("unexpected ready line: {line}"));
    assert!(address.starts_with("http://127.0.0.1:"));
    http_health(address);
    (child, address.to_owned())
}

fn run(cwd: &Path, config: Option<&str>, env: Option<(&str, &Path)>, args: &[&str]) -> Output {
    let mut cmd = inference();
    cmd.current_dir(cwd);
    if let Some((k, v)) = env {
        cmd.env(k, v);
    }
    if let Some(cfg) = config {
        cmd.args(["--config", cfg]);
    }
    cmd.args(args).output().unwrap()
}

fn ok(cwd: &Path, config: Option<&str>, env: Option<(&str, &Path)>, args: &[&str]) -> String {
    let out = run(cwd, config, env, args);
    assert!(
        out.status.success(),
        "{args:?} failed ({:?}): {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

fn seed_weights(root: &Path) {
    fs::create_dir_all(root).unwrap();
    fs::write(root.join("single.gguf"), b"abc").unwrap();
    fs::write(root.join("shard-00001-of-00002.gguf"), b"abc").unwrap();
    fs::write(root.join("shard-00002-of-00002.gguf"), b"def").unwrap();
}

fn write_cfg(config: &Path, model_root: &str, extra_model: &str) {
    let body = format!(
        "{{\n// keep-operator-comment\n\"version\":1,\n\"listen\":\"127.0.0.1:0\",\n\"admin_token_file\":\"private/admin.token\",\n\"inference_token_file\":\"private/inference.token\",\n\"model_root\":\"{model_root}\",\n\"defaults\":{{\"context\":2048}},\n\"models\":[{extra_model}]\n}}\n"
    );
    fs::write(config, body).unwrap();
}

#[cfg(unix)]
fn dir_mode(path: &Path) -> u32 {
    use std::os::unix::fs::PermissionsExt;
    fs::metadata(path).unwrap().permissions().mode() & 0o777
}

#[test]
fn o2_basename_relative_config_lifecycle_and_second_spelling() {
    let fixture = Fixture::new();
    let cfg_dir = fixture.0.join("operator café dir");
    fs::create_dir_all(&cfg_dir).unwrap();
    #[cfg(unix)]
    let mode_before = dir_mode(&cfg_dir);

    ok(&cfg_dir, Some("inference.jsonc"), None, &["config", "init"]);
    let admin_tok = fs::read(cfg_dir.join("private/admin.token")).unwrap();
    let inf_tok = fs::read(cfg_dir.join("private/inference.token")).unwrap();
    assert_ne!(admin_tok, inf_tok);
    #[cfg(unix)]
    assert_eq!(dir_mode(&cfg_dir), mode_before);

    // Second init must refuse without overwriting tokens.
    let clobber = run(&cfg_dir, Some("inference.jsonc"), None, &["config", "init"]);
    assert!(!clobber.status.success());
    assert_eq!(
        fs::read(cfg_dir.join("private/admin.token")).unwrap(),
        admin_tok
    );
    assert_eq!(
        fs::read(cfg_dir.join("private/inference.token")).unwrap(),
        inf_tok
    );

    let chk = ok(
        &cfg_dir,
        Some("inference.jsonc"),
        None,
        &["config", "check", "--json"],
    );
    assert_eq!(chk.trim(), "{\"valid\":true}");

    let weights = cfg_dir.join("weights dir");
    seed_weights(&weights);
    let cfg_file = cfg_dir.join("inference.jsonc");
    write_cfg(&cfg_file, "weights dir", "");

    // O-2: serve with bare basename --config inference.jsonc.
    let (srv, url) = launch(&cfg_dir, Some("inference.jsonc"), None);
    let ep = ["--endpoint", url.as_str()];
    ok(
        &cfg_dir,
        Some("inference.jsonc"),
        None,
        &["models", "add", "single", "single.gguf", ep[0], ep[1]],
    );
    ok(
        &cfg_dir,
        Some("inference.jsonc"),
        None,
        &[
            "models",
            "add",
            "split",
            "shard-00001-of-00002.gguf",
            ep[0],
            ep[1],
        ],
    );
    ok(
        &cfg_dir,
        Some("inference.jsonc"),
        None,
        &["models", "verify", "single", ep[0], ep[1]],
    );
    ok(
        &cfg_dir,
        Some("inference.jsonc"),
        None,
        &["models", "verify", "split", ep[0], ep[1]],
    );
    drop(srv);

    // Restart from parent using a second spelling ("./operator café dir/inference.jsonc").
    let (_srv2, url2) = launch(
        &fixture.0,
        Some("./operator café dir/inference.jsonc"),
        None,
    );
    let alt = Some("operator café dir/inference.jsonc");
    let ep2 = ["--endpoint", url2.as_str()];
    ok(
        &fixture.0,
        alt,
        None,
        &["models", "verify", "single", ep2[0], ep2[1]],
    );
    ok(
        &fixture.0,
        alt,
        None,
        &["models", "verify", "split", ep2[0], ep2[1]],
    );
    ok(
        &fixture.0,
        alt,
        None,
        &["models", "remove", "single", ep2[0], ep2[1]],
    );
    ok(
        &fixture.0,
        alt,
        None,
        &["models", "remove", "split", ep2[0], ep2[1]],
    );

    assert_eq!(fs::read(weights.join("single.gguf")).unwrap(), b"abc");
    assert_eq!(
        fs::read(weights.join("shard-00002-of-00002.gguf")).unwrap(),
        b"def"
    );
    let saved = fs::read_to_string(&cfg_file).unwrap();
    assert!(saved.contains("// keep-operator-comment"));
    assert!(saved.contains("\"context\":2048"));
    assert!(!cfg_dir.join("operator café dir").exists());
    assert_eq!(
        fs::read(cfg_dir.join("private/admin.token")).unwrap(),
        admin_tok
    );
    assert_eq!(
        fs::read(cfg_dir.join("private/inference.token")).unwrap(),
        inf_tok
    );
    #[cfg(unix)]
    assert_eq!(dir_mode(&cfg_dir), mode_before);
}

#[test]
fn o1_nested_relative_config_lifecycle_and_parent_traversal_restart() {
    let fixture = Fixture::new();
    let cfg_dir = fixture.0.join("sub café");
    let sibling = fixture.0.join("other");
    fs::create_dir_all(&sibling).unwrap();
    let nested = Some("sub café/inference.jsonc");

    ok(&fixture.0, nested, None, &["config", "init"]);
    assert_eq!(
        ok(&fixture.0, nested, None, &["config", "check", "--json"]).trim(),
        "{\"valid\":true}"
    );
    let weights = cfg_dir.join("weights dir");
    seed_weights(&weights);
    let cfg_file = cfg_dir.join("inference.jsonc");
    write_cfg(&cfg_file, "weights dir", "");

    let (srv, url) = launch(&fixture.0, nested, None);
    let ep = ["--endpoint", url.as_str()];
    // O-1: models add on nested relative --config must not double-prefix "sub café".
    ok(
        &fixture.0,
        nested,
        None,
        &["models", "add", "single", "single.gguf", ep[0], ep[1]],
    );
    ok(
        &fixture.0,
        nested,
        None,
        &[
            "models",
            "add",
            "split",
            "shard-00001-of-00002.gguf",
            ep[0],
            ep[1],
        ],
    );
    let persisted = fs::read_to_string(&cfg_file).unwrap();
    assert!(
        !persisted.contains("sub café"),
        "spurious nested prefix in config: {persisted}"
    );
    ok(
        &fixture.0,
        nested,
        None,
        &["models", "verify", "single", ep[0], ep[1]],
    );
    ok(
        &fixture.0,
        nested,
        None,
        &["models", "verify", "split", ep[0], ep[1]],
    );
    drop(srv);

    // Restart from sibling dir using "../sub café/inference.jsonc", then verify via "./inference.jsonc".
    let (_srv2, url2) = launch(&sibling, Some("../sub café/inference.jsonc"), None);
    let dot = Some("./inference.jsonc");
    let ep2 = ["--endpoint", url2.as_str()];
    ok(
        &cfg_dir,
        dot,
        None,
        &["models", "verify", "single", ep2[0], ep2[1]],
    );
    ok(
        &cfg_dir,
        dot,
        None,
        &["models", "verify", "split", ep2[0], ep2[1]],
    );
    ok(
        &cfg_dir,
        dot,
        None,
        &["models", "remove", "single", ep2[0], ep2[1]],
    );
    ok(
        &cfg_dir,
        dot,
        None,
        &["models", "remove", "split", ep2[0], ep2[1]],
    );
    assert!(!cfg_dir.join("sub café").exists());
    assert_eq!(fs::read(weights.join("single.gguf")).unwrap(), b"abc");
}

#[test]
fn platform_default_manual_entry_and_invalid_config_paths() {
    let fixture = Fixture::new();
    let env_home = fixture.0.join("isolated_home");
    fs::create_dir_all(&env_home).unwrap();
    #[cfg(windows)]
    let (env_key, cfg_dir) = ("APPDATA", env_home.join("Inference"));
    #[cfg(not(windows))]
    let (env_key, cfg_dir) = ("XDG_CONFIG_HOME", env_home.join("inference"));
    let env = Some((env_key, env_home.as_path()));

    ok(&fixture.0, None, env, &["config", "init"]);
    assert_eq!(
        ok(&fixture.0, None, env, &["config", "check", "--json"]).trim(),
        "{\"valid\":true}"
    );
    let weights = cfg_dir.join("weights");
    seed_weights(&weights);
    fs::write(weights.join("manual.gguf"), b"xyz").unwrap();
    let cfg_file = cfg_dir.join("inference.jsonc");
    write_cfg(
        &cfg_file,
        "weights",
        "{\"id\":\"manual\",\"path\":\"weights/manual.gguf\"}",
    );

    let (srv, url) = launch(&fixture.0, None, env);
    ok(
        &fixture.0,
        None,
        env,
        &["models", "add", "added", "single.gguf", "--endpoint", &url],
    );
    drop(srv);

    // Restart via absolute spelling of the exact same platform-default file.
    let abs = cfg_file.to_str().unwrap();
    let (_srv2, url2) = launch(&fixture.0, Some(abs), None);
    let listed = ok(
        &fixture.0,
        Some(abs),
        None,
        &["models", "list", "--endpoint", &url2],
    );
    assert!(listed.contains("\"manual\"") && listed.contains("\"added\""));
    ok(
        &fixture.0,
        Some(abs),
        None,
        &["models", "verify", "added", "--endpoint", &url2],
    );
    ok(
        &fixture.0,
        Some(abs),
        None,
        &["models", "remove", "added", "--endpoint", &url2],
    );

    // Invalid config path forms must fail explicitly with InvalidInput (exit 2) without writing.
    for bad in ["", ".", "..", "sub/"] {
        let out = run(&fixture.0, Some(bad), None, &["config", "init"]);
        assert_eq!(
            out.status.code(),
            Some(2),
            "expected exit 2 for bad config {bad:?}, got {:?} stderr={}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
    }
    #[cfg(unix)]
    {
        let link = fixture.0.join("link.jsonc");
        std::os::unix::fs::symlink(&cfg_file, &link).unwrap();
        let out = run(&fixture.0, Some("link.jsonc"), None, &["config", "check"]);
        assert!(
            !out.status.success(),
            "leaf symlink config must be rejected"
        );
    }
}
