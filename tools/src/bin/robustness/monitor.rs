use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::Duration,
};

use super::args::Result;

#[cfg(target_os = "linux")]
use std::process::Command;

#[derive(Clone, Copy, Debug, Default)]
pub struct Sample {
    pub rss_mib: u64,
    pub vram_mib: u64,
    pub fds: u64,
}

impl Sample {
    pub fn json(self) -> String {
        format!(
            r#"{{"rss_mib":{},"vram_mib":{},"fds":{}}}"#,
            self.rss_mib, self.vram_mib, self.fds
        )
    }
}

pub struct Monitor {
    stop: Arc<AtomicBool>,
    join: JoinHandle<Result<Vec<Sample>>>,
}

impl Monitor {
    pub fn start(pid: u32) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&stop);
        let join = thread::spawn(move || {
            let mut samples = Vec::new();
            while !flag.load(Ordering::Relaxed) {
                samples.push(capture(pid)?);
                thread::sleep(Duration::from_secs(1));
            }
            Ok(samples)
        });
        Self { stop, join }
    }

    pub fn finish(self) -> Result<Vec<Sample>> {
        self.stop.store(true, Ordering::Relaxed);
        self.join
            .join()
            .map_err(|_| "telemetry thread panicked".to_owned())?
    }
}

pub fn capture(pid: u32) -> Result<Sample> {
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        Err("robustness requires Linux / WSL".into())
    }
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string(format!("/proc/{pid}/status"))
            .map_err(|e| format!("read process status: {e}"))?;
        let rss_kib = status
            .lines()
            .find_map(|line| {
                line.strip_prefix("VmRSS:")
                    .and_then(|v| v.split_whitespace().next())
                    .and_then(|v| v.parse::<u64>().ok())
            })
            .ok_or("VmRSS unavailable")?;
        let fds = std::fs::read_dir(format!("/proc/{pid}/fd"))
            .map_err(|e| format!("count open descriptors: {e}"))?
            .count() as u64;
        let output = Command::new("nvidia-smi")
            .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
            .output()
            .map_err(|e| format!("nvidia-smi: {e}"))?;
        if !output.status.success() {
            return Err("nvidia-smi memory query failed".into());
        }
        let vram_mib = String::from_utf8_lossy(&output.stdout)
            .lines()
            .next()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .ok_or("GPU memory metric unavailable")?;
        Ok(Sample {
            rss_mib: rss_kib.div_ceil(1024),
            vram_mib,
            fds,
        })
    }
}

pub fn peak(samples: &[Sample]) -> Result<Sample> {
    if samples.is_empty() {
        return Err("no process samples recorded".into());
    }
    Ok(Sample {
        rss_mib: samples.iter().map(|s| s.rss_mib).max().unwrap(),
        vram_mib: samples.iter().map(|s| s.vram_mib).max().unwrap(),
        fds: samples.iter().map(|s| s.fds).max().unwrap(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peaks_each_resource_independently() {
        let data = [
            Sample {
                rss_mib: 1,
                vram_mib: 8,
                fds: 2,
            },
            Sample {
                rss_mib: 4,
                vram_mib: 3,
                fds: 5,
            },
        ];
        let p = peak(&data).unwrap();
        assert_eq!((p.rss_mib, p.vram_mib, p.fds), (4, 8, 5));
    }
}
