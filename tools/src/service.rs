//! Launch the product with an isolated, owner-only configuration for API checks.
use inference_engine::{CpuKernel, CudaCompute, Device, json};
use std::{
    fs,
    io::{self, BufRead, BufReader},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::mpsc,
    thread,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub struct Launch<'a> {
    pub binary: &'a Path,
    pub model: &'a Path,
    pub id: &'a str,
    pub device: Device,
    pub context: usize,
    pub output: usize,
    pub options: &'a [(String, String)],
}

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        for file in [
            "private/admin.token",
            "private/inference.token",
            "test.jsonc",
        ] {
            let _ = fs::remove_file(self.0.join(file));
        }
        for dir in ["private", "weights", "data/prefix", "data", ""] {
            let _ = fs::remove_dir(self.0.join(dir));
        }
    }
}
pub struct Service {
    child: Child,
    pub port: u16,
    dir: Scratch,
    binary: PathBuf,
}

impl Launch<'_> {
    fn settings(&self) -> Result<String> {
        let placement = match self.device {
            Device::Cpu(CpuKernel::Avx2Packed) => r#""device":"cpu","kernel":"avx2-packed""#,
            Device::Cuda {
                ordinal: 0,
                compute: CudaCompute::Balanced,
            } => r#""device":"cuda:0","profile":"balanced""#,
            Device::Cuda {
                ordinal: 0,
                compute: CudaCompute::F32,
            } => r#""device":"cuda:0","profile":"strict""#,
            _ => return Err("unsupported verification profile".into()),
        };
        let mut limits = Vec::new();
        let mut extra = String::new();
        for (k, v) in self.options {
            let number = v.parse::<usize>()?;
            match k.as_str() {
                "--threads" => extra.push_str(&format!(r#","threads":{number}"#)),
                "--max-active" | "--max-pending" | "--max-batch" | "--workspace-mib" => {
                    let key = k[2..].replace('-', "_");
                    limits.push(format!(r#""{key}":{number}"#));
                }
                _ => return Err(format!("unsupported verification option {k}").into()),
            }
        }
        let path = fs::canonicalize(self.model)?;
        let parent = path.parent().ok_or("missing model parent")?;
        let quote = |p: &Path| -> Result<String> {
            Ok(json::quote(p.to_str().ok_or("non-UTF8 model path")?))
        };
        Ok(format!(
            r#"{{"version":1,"listen":"127.0.0.1:0","model_root":{},{}{},"limits":{{{}}},"cache":{{"limit_mib":0}},"defaults":{{"max_new_tokens":{}}},"models":[{{"id":{},"path":{},"context":{}}}]}}"#,
            quote(parent)?,
            placement,
            extra,
            limits.join(","),
            self.output,
            json::quote(self.id),
            quote(&path)?,
            self.context
        ))
    }
    pub fn start(&self) -> Result<Service> {
        let path = std::env::temp_dir().join(format!(
            "inference-check-{}-{}",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
        ));
        fs::create_dir(&path)?;
        let dir = Scratch(path);
        let config = dir.0.join("test.jsonc");
        let init = Command::new(self.binary)
            .arg("--config")
            .arg(&config)
            .args(["config", "init"])
            .stdout(Stdio::null())
            .status()?;
        if !init.success() {
            return Err("config init failed".into());
        }
        fs::write(&config, self.settings()?)?;
        let child = Command::new(self.binary)
            .arg("--config")
            .arg(&config)
            .arg("serve")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .spawn()?;
        let mut service = Service {
            child,
            port: 0,
            dir,
            binary: self.binary.to_owned(),
        };
        let stdout = service
            .child
            .stdout
            .take()
            .ok_or("missing service stdout")?;
        let (tx, rx) = mpsc::sync_channel(1);
        thread::spawn(move || {
            let mut line = String::new();
            let ready = BufReader::new(stdout).read_line(&mut line).map(|_| line);
            let _ = tx.send(ready);
        });
        let ready = rx.recv_timeout(Duration::from_secs(90))??;
        service.port = ready
            .trim()
            .strip_prefix("Inference ready at http://127.0.0.1:")
            .ok_or("invalid readiness line")?
            .parse()?;
        if service.port == 0 {
            return Err("server reported port zero".into());
        }
        service.admin(&["models", "load", self.id])?;
        Ok(service)
    }
}
impl Service {
    pub fn id(&self) -> u32 {
        self.child.id()
    }
    pub fn admin(&self, args: &[&str]) -> Result<String> {
        let out = Command::new(&self.binary)
            .arg("--config")
            .arg(self.dir.0.join("test.jsonc"))
            .args(args)
            .arg("--endpoint")
            .arg(format!("http://127.0.0.1:{}", self.port))
            .output()?;
        if !out.status.success() {
            return Err(io::Error::other(String::from_utf8_lossy(&out.stderr)).into());
        }
        Ok(String::from_utf8(out.stdout)?)
    }
}

impl Drop for Service {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
