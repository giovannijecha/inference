use std::{
    io::{BufRead, BufReader},
    path::Path,
    process::{Child, Command, Stdio},
    sync::mpsc,
    thread,
    time::Duration,
};

use super::super::{Profile, VerifyResult, http, require};

#[derive(Clone, Copy)]
pub(super) struct Limits {
    pub context: usize,
    pub active: usize,
    pub batch: usize,
    pub retained: usize,
    pub pending: usize,
    pub workspace_mib: usize,
}

impl Limits {
    pub fn normal(profile: Profile) -> Self {
        Self {
            context: if matches!(profile, Profile::CpuPacked) {
                512
            } else {
                4096
            },
            active: 4,
            batch: if matches!(profile, Profile::CpuPacked) {
                1
            } else {
                4
            },
            retained: 4,
            pending: 4,
            workspace_mib: 4096,
        }
    }
}

pub(super) struct Process {
    child: Child,
    pub port: u16,
}

impl Process {
    pub fn start(
        binary: &Path,
        model: &Path,
        profile: Profile,
        limits: Limits,
    ) -> VerifyResult<Self> {
        let mut command = Command::new(binary);
        command
            .arg("serve")
            .arg(model)
            .arg("--port")
            .arg("0")
            .arg("--model-id")
            .arg("api-concurrent")
            .arg("--context")
            .arg(limits.context.to_string())
            .arg("--max-new-tokens")
            .arg("8")
            .arg("--max-active")
            .arg(limits.active.to_string())
            .arg("--max-batch")
            .arg(limits.batch.to_string())
            .arg("--max-retained")
            .arg(limits.retained.to_string())
            .arg("--max-pending")
            .arg(limits.pending.to_string())
            .arg("--workspace-mib")
            .arg(limits.workspace_mib.to_string())
            .arg("--timing")
            .arg("true")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        match profile {
            Profile::CpuPacked => {
                command.args([
                    "--device",
                    "cpu",
                    "--kernel",
                    "avx2-packed",
                    "--threads",
                    "4",
                ]);
            }
            Profile::CudaF32 => {
                command.args(["--device", "cuda", "--cuda-compute", "f32"]);
            }
            Profile::CudaQ16 => {
                command.args(["--device", "cuda", "--cuda-compute", "q16"]);
            }
        }
        let mut child = command.spawn()?;
        let stdout = child.stdout.take().ok_or("missing CLI stdout")?;
        let (sender, receiver) = mpsc::sync_channel(1);
        thread::spawn(move || {
            let mut line = String::new();
            let result = BufReader::new(stdout).read_line(&mut line).map(|_| line);
            let _ = sender.send(result);
        });
        let line = match receiver.recv_timeout(Duration::from_secs(90)) {
            Ok(Ok(line)) => line,
            other => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("CLI readiness failed: {other:?}").into());
            }
        };
        let Some(address) = line
            .trim()
            .strip_prefix("Inference ready at http://127.0.0.1:")
        else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("unexpected CLI readiness line: {line:?}").into());
        };
        let port: u16 = address.parse()?;
        require(port != 0, "CLI assigned port zero")?;
        let health = http::finish(http::prepare(port, "GET", "/health", None)?)?;
        require(health.status == 200, "concurrent CLI health failed")?;
        Ok(Self { child, port })
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
