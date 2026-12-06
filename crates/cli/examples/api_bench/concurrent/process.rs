use std::{
    error::Error,
    io::{BufRead, BufReader},
    process::{Child, Command, Stdio},
};

use crate::args::{Args, Profile};

pub struct ServerProcess {
    child: Child,
    pub port: u16,
}

impl ServerProcess {
    pub fn id(&self) -> u32 {
        self.child.id()
    }

    pub fn start(args: &Args) -> Result<Self, Box<dyn Error>> {
        let mut command = Command::new(args.binary.as_ref().ok_or("missing CLI binary")?);
        command
            .arg("serve")
            .arg(&args.model)
            .arg("--context")
            .arg(args.context.to_string())
            .arg("--max-new-tokens")
            .arg(if matches!(args.profile, Profile::Avx2Packed) {
                "8"
            } else {
                "64"
            })
            .arg("--model-id")
            .arg("api-bench")
            .arg("--port")
            .arg("0")
            .stdout(Stdio::piped());
        match args.profile {
            Profile::Avx2Packed => {
                command.args(["--device", "cpu", "--kernel", "avx2-packed"]);
            }
            Profile::CudaF32 => {
                command.args(["--device", "cuda", "--cuda-compute", "f32"]);
            }
            Profile::CudaQ16 => {
                command.args(["--device", "cuda", "--cuda-compute", "q16"]);
            }
        }
        for (key, value) in &args.serve_options {
            command.arg(key).arg(value);
        }
        let mut child = command.spawn()?;
        let mut ready = String::new();
        let count = BufReader::new(child.stdout.take().ok_or("missing CLI stdout")?)
            .read_line(&mut ready)?;
        let Some(address) = ready
            .trim()
            .strip_prefix("Inference ready at http://127.0.0.1:")
        else {
            let status = child.try_wait()?;
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("CLI did not report loopback readiness (bytes={count}, exit={status:?}, line={ready:?})").into());
        };
        let port = match address.parse::<u16>() {
            Ok(port) if port != 0 => port,
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("CLI reported invalid bound port: {address:?}").into());
            }
        };
        Ok(Self { child, port })
    }
}

impl Drop for ServerProcess {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
