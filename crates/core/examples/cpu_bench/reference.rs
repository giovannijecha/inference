use inference_core::Device;
use std::env;
use std::fs;
use std::io::{self, ErrorKind};
use std::net::{Ipv4Addr, TcpListener};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

#[path = "reference/http.rs"]
mod http;
#[path = "reference/json.rs"]
mod json;
#[path = "reference/stream.rs"]
mod stream;
#[cfg(test)]
#[path = "reference/tests.rs"]
mod tests;

const START_TIMEOUT: Duration = Duration::from_secs(120);
const PROBE_TIMEOUT: Duration = Duration::from_millis(500);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(600);
const MAX_JSON: usize = 4 * 1024 * 1024;

/// A fresh b12973 process for sequential, uncached benchmark requests.
pub(super) struct Reference {
    // Field order matters: stop and reap the child before removing its directory.
    child: ServerChild,
    _scratch: Scratch,
    port: u16,
    startup_ms: f64,
}

#[derive(Debug)]
pub(super) struct Measurement {
    pub(super) ids: Vec<u32>,
    /// Server-reported prompt work, not the configured context capacity.
    pub(super) prompt_tokens: usize,
    pub(super) prompt_ms: f64,
    /// From the start of the HTTP request to the first SSE event with IDs.
    pub(super) ttft_ms: f64,
    /// From the first to the last SSE event with IDs (zero for a single event).
    pub(super) decode_ms: f64,
}

impl Reference {
    pub(super) fn start(
        exe: &Path,
        model: &Path,
        context: usize,
        device: Device,
    ) -> io::Result<Self> {
        let context = positive_i32(context, "context size")?;
        let exe = local_file(exe)?;
        let model = local_file(model)?;
        let reservation = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
        let port = reservation.local_addr()?.port();
        let scratch = Scratch::new()?;
        let mut command = server_command(&exe, &model, context, port, &scratch.0, device);

        // The server takes a port number, not a listening socket. Release it as
        // late as possible; a competing bind can still make startup fail.
        drop(reservation);
        let start = Instant::now();
        let mut child = ServerChild(command.spawn()?);
        wait_ready(&mut child.0, port, start + START_TIMEOUT)?;
        Ok(Self {
            child,
            _scratch: scratch,
            port,
            startup_ms: millis(start.elapsed()),
        })
    }

    pub(super) fn startup_ms(&self) -> f64 {
        self.startup_ms
    }

    pub(super) fn pid(&self) -> u32 {
        self.child.0.id()
    }

    pub(super) fn tokenize(&self, text: &str) -> io::Result<Vec<u32>> {
        tokenize(self.port, text)
    }

    pub(super) fn run(&self, tokens: &[u32], max_new: usize) -> io::Result<Measurement> {
        run(self.port, tokens, max_new)
    }
}

fn server_command(
    exe: &Path,
    model: &Path,
    context: i32,
    port: u16,
    scratch: &Path,
    device: Device,
) -> Command {
    let mut command = Command::new(exe);
    // Do not inherit profiles, model URLs, proxy settings or thread overrides.
    command.env_clear();
    #[cfg(windows)]
    if let Some(root) = env::var_os("SystemRoot") {
        command.env("SystemRoot", root);
    }
    command
        .current_dir(scratch)
        .env("TMPDIR", scratch)
        .env("TEMP", scratch)
        .env("TMP", scratch)
        .env("LLAMA_CACHE", scratch)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .args(["--offline", "--host", "127.0.0.1", "--port"])
        .arg(port.to_string())
        .args(["--no-webui", "--no-warmup", "-m"])
        .arg(model)
        .arg("-c")
        .arg(context.to_string());
    match device {
        Device::Cpu(_) => {
            command.args(["-lm", "none", "--device", "none", "-ngl", "0"]);
        }
        Device::Cuda { ordinal, .. } => {
            command.args(["-lv", "4", "-b", "512", "-ub", "512", "-lm", "none"]);
            command.args([
                "--device",
                &format!("CUDA{ordinal}"),
                "-ngl",
                "all",
                "--fit",
                "off",
            ]);
        }
    }
    command.args([
        "-np", "1", "-t", "1", "-tb", "1", "-ctk", "f32", "-ctv", "f32",
    ]);
    match device {
        Device::Cpu(_) => {
            command.args(["-fa", "off", "--no-repack"]);
        }
        Device::Cuda { .. } => {
            command.args(["-fa", "on"]);
        }
    }
    command.args([
        "--no-cache-prompt",
        "--cache-reuse",
        "0",
        "--cache-ram",
        "0",
    ]);
    command
}

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> io::Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = local_path(&env::temp_dir())?;
        let builder = fs::DirBuilder::new();
        #[cfg(unix)]
        let builder = {
            use std::os::unix::fs::DirBuilderExt;
            let mut builder = builder;
            builder.mode(0o700);
            builder
        };
        for _ in 0..32 {
            let nonce = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = root.join(format!("inference-cpu-ref-{}-{nonce}", std::process::id()));
            match builder.create(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
        Err(io::Error::new(
            ErrorKind::AlreadyExists,
            "cannot create reference scratch directory",
        ))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct ServerChild(Child);

impl Drop for ServerChild {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

pub(super) fn require_build(exe: &Path) -> io::Result<()> {
    let scratch = Scratch::new()?;
    let mut command = Command::new(local_file(exe)?);
    command.env_clear();
    #[cfg(windows)]
    if let Some(root) = env::var_os("SystemRoot") {
        command.env("SystemRoot", root);
    }
    let probe = command
        .current_dir(&scratch.0)
        .stdin(Stdio::null())
        .args(["--offline", "--version"])
        .output()?;
    let exact =
        |text: &[u8]| String::from_utf8_lossy(text).contains("(build 12973, commit 59b716523)");
    if !probe.status.success() || !(exact(&probe.stdout) || exact(&probe.stderr)) {
        return Err(invalid(
            "reference must report llama.cpp b12973 (59b716523)",
        ));
    }
    Ok(())
}

fn local_file(path: &Path) -> io::Result<PathBuf> {
    let path = local_path(path)?;
    if !path.metadata()?.is_file() {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "reference paths must name local files",
        ));
    }
    Ok(path)
}

fn local_path(path: &Path) -> io::Result<PathBuf> {
    reject_remote(path)?;
    let path = path.canonicalize()?;
    reject_remote(&path)?;
    Ok(path)
}

fn reject_remote(path: &Path) -> io::Result<()> {
    let url = path
        .as_os_str()
        .as_encoded_bytes()
        .windows(3)
        .any(|p| p == b"://");
    #[cfg(windows)]
    let network_or_device = matches!(
        path.components().next(),
        Some(std::path::Component::Prefix(prefix))
            if !matches!(prefix.kind(), std::path::Prefix::Disk(_) | std::path::Prefix::VerbatimDisk(_))
    );
    #[cfg(not(windows))]
    let network_or_device = false;
    if url || network_or_device {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "reference requires local paths",
        ));
    }
    Ok(())
}

fn positive_i32(value: usize, name: &str) -> io::Result<i32> {
    i32::try_from(value).ok().filter(|n| *n > 0).ok_or_else(|| {
        io::Error::new(
            ErrorKind::InvalidInput,
            format!("invalid reference {name}: {value}"),
        )
    })
}

fn wait_ready(child: &mut Child, port: u16, deadline: Instant) -> io::Result<()> {
    loop {
        require_running(child)?;
        let now = Instant::now();
        if now >= deadline {
            return Err(io::Error::new(
                ErrorKind::TimedOut,
                "llama-server did not become ready",
            ));
        }
        match health(port, deadline.min(now + PROBE_TIMEOUT)) {
            Ok(true) => return require_running(child),
            Ok(false) => (),
            Err(e)
                if matches!(
                    e.kind(),
                    ErrorKind::ConnectionRefused
                        | ErrorKind::ConnectionReset
                        | ErrorKind::ConnectionAborted
                        | ErrorKind::UnexpectedEof
                        | ErrorKind::TimedOut
                        | ErrorKind::WouldBlock
                ) => {}
            Err(e) => return Err(e),
        }
        thread::sleep(
            Duration::from_millis(50).min(deadline.saturating_duration_since(Instant::now())),
        );
    }
}

fn require_running(child: &mut Child) -> io::Result<()> {
    if let Some(status) = child.try_wait()? {
        return Err(io::Error::other(format!(
            "llama-server exited during startup: {status}"
        )));
    }
    Ok(())
}

fn health(port: u16, deadline: Instant) -> io::Result<bool> {
    let reply = http::request(port, "/health", None, deadline)?;
    if reply.status == 503 {
        return Ok(false);
    }
    let body = reply.json_body("/health")?;
    match json::parse(&body)?.field("status")? {
        json::Value::String(status) if status == "ok" => Ok(true),
        _ => Err(invalid("unexpected llama-server /health status")),
    }
}

fn tokenize(port: u16, text: &str) -> io::Result<Vec<u32>> {
    let body = format!(
        r#"{{"content":{},"add_special":false,"parse_special":false,"with_pieces":false}}"#,
        json::quote(text),
    );
    let response = http::request(
        port,
        "/tokenize",
        Some(&body),
        Instant::now() + REQUEST_TIMEOUT,
    )?;
    json::parse(&response.json_body("/tokenize")?)?
        .field("tokens")?
        .ids()
}

fn run(port: u16, tokens: &[u32], max_new: usize) -> io::Result<Measurement> {
    if tokens.is_empty() {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "reference requires a nonempty prompt",
        ));
    }
    let max_new = positive_i32(max_new, "generation limit")?;
    let body = format!(
        concat!(
            r#"{{"prompt":{tokens:?},"n_predict":{max_new},"stream":true,"return_tokens":true,"#,
            r#""temperature":-1,"top_k":0,"top_p":1,"min_p":0,"repeat_penalty":1,"#,
            r#""repeat_last_n":0,"presence_penalty":0,"frequency_penalty":0,"dry_multiplier":0,"#,
            r#""samplers":["temperature"],"dynatemp_range":0,"seed":1,"cache_prompt":false,"n_cache_reuse":0,"stop":[]}}"#,
        ),
        tokens = tokens,
        max_new = max_new,
    );
    let start = Instant::now();
    let reply = http::request(port, "/completion", Some(&body), start + REQUEST_TIMEOUT)?;
    reply.require("/completion", "text/event-stream")?;
    stream::measure(reply, start)
}

fn millis(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, message.into())
}
