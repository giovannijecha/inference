//! Driver telemetry for CUDA campaigns. Times are receipt times on this host.
use crate::bench::{BenchError, Result};
use inference_engine::Device;
use std::{
    fs::{self, File},
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Child, Command, Stdio},
    thread::{self, JoinHandle},
    time::{SystemTime, UNIX_EPOCH},
};

pub(super) struct Monitor {
    child: Child,
    reader: Option<JoinHandle<std::io::Result<()>>>,
    expected: u32,
}

impl Monitor {
    pub fn start(device: Device, class: &str, path: &Path) -> Result<Option<Self>> {
        let Device::Cuda { ordinal, .. } = device else {
            return Ok(None);
        };
        let expected = class
            .parse::<u32>()
            .ok()
            .filter(|v| *v > 0)
            .ok_or_else(|| BenchError::invalid("CUDA clock-class must be memory MHz"))?;
        let mut output = File::create(path)?;
        writeln!(
            output,
            "unix_us, memory_mhz, sm_mhz, used_mib, utilization_pct, temperature_c, power_w"
        )?;
        let mut child=Command::new("nvidia-smi")
            .args(["-i",&ordinal.to_string(),"--query-gpu=clocks.mem,clocks.sm,memory.used,utilization.gpu,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits","-lms","100"])
            .stdin(Stdio::null()).stdout(Stdio::piped()).spawn()?;
        let pipe = child.stdout.take().expect("piped telemetry");
        let reader = thread::spawn(move || {
            for line in BufReader::new(pipe).lines() {
                let stamp = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_micros();
                writeln!(output, "{stamp}, {}", line?)?;
            }
            Ok(())
        });
        Ok(Some(Self {
            child,
            reader: Some(reader),
            expected,
        }))
    }

    pub fn verify(mut self, path: &Path, interval: Option<(u128, u128)>) -> Result<bool> {
        self.stop()?;
        let Some((start, end)) = interval else {
            return Ok(false);
        };
        Ok(matches(
            &fs::read_to_string(path)?,
            start,
            end,
            self.expected,
        ))
    }

    fn stop(&mut self) -> Result<()> {
        if let Some(reader) = self.reader.take() {
            let _ = self.child.kill();
            self.child.wait()?;
            reader
                .join()
                .map_err(|_| BenchError::invalid("telemetry reader failed"))??;
        }
        Ok(())
    }
}

impl Drop for Monitor {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

fn matches(data: &str, start: u128, end: u128, expected: u32) -> bool {
    let mut previous = start;
    let mut count = 0;
    for line in data.lines().skip(1) {
        let mut fields = line.split(',').map(str::trim);
        let Some(t) = fields.next().and_then(|f| f.parse::<u128>().ok()) else {
            return false;
        };
        if !(start..=end).contains(&t) {
            continue;
        }
        if t < previous
            || t - previous > 300_000
            || fields.next().and_then(|f| f.parse().ok()) != Some(expected)
        {
            return false;
        }
        previous = t;
        count += 1;
    }
    count >= 2 && end - previous <= 300_000
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_observed_matching_windows_count() {
        let trace = "time,mhz\n0,9001\n100000,14001\n200000,14001\n300000,11001\n";
        assert!(matches(trace, 10000, 240000, 14001));
        assert!(!matches(trace, 10000, 300000, 14001));
        assert!(!matches(trace, 10000, 180000, 14001));
        assert!(!matches(trace, 400000, 900000, 14001));
    }
}
