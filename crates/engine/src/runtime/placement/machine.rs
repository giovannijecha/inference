//! Cached hardware bandwidth probe (`machine_profile.json`) used by placement
//! planning to predict tier viability (VRAM / PinnedHost / SsdBacked) from
//! measured device, PCIe, host RAM, and NVMe throughput.

#![cfg_attr(not(feature = "cuda"), allow(dead_code))]

use std::{
    fs::{self, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    time::Instant,
};

use crate::json;

const PROFILE_SCHEMA_VERSION: u32 = 1;
const PROFILE_FILENAME: &str = "machine_profile.json";

/// Measured per-tier hardware bandwidths (GB/s) for the local machine.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct MachineProfile {
    pub(crate) schema_version: u32,
    pub(crate) gpu_name: String,
    pub(crate) vram_total_mib: u64,
    pub(crate) cache_dir: String,
    pub(crate) vram_d2d_gb_s: f64,
    pub(crate) pcie_h2d_gb_s: f64,
    pub(crate) pcie_d2h_gb_s: f64,
    pub(crate) host_ram_gb_s: f64,
    pub(crate) nvme_seq_read_gb_s: f64,
    pub(crate) nvme_rand64k_read_gb_s: f64,
}

/// Query the selected hardware without loading any model weights.
pub fn device_capacity(device: crate::Device) -> crate::Result<Option<crate::DeviceMemory>> {
    match device {
        crate::Device::Cpu(_) => Ok(None),
        #[cfg(feature = "cuda")]
        crate::Device::Cuda { ordinal, compute } => crate::cuda::Cuda::open(ordinal, compute)?
            .memory()
            .map(Some),
        #[cfg(not(feature = "cuda"))]
        crate::Device::Cuda { .. } => Err(crate::Error::Unsupported(
            "CUDA support is not enabled".into(),
        )),
    }
}

/// Report the same tier measurements used by the placement planner.
pub fn machine_profile(device: crate::Device, dir: &Path) -> crate::Result<String> {
    fs::create_dir_all(dir)?;
    let profile = match device {
        crate::Device::Cpu(_) => MachineProfile::load_or_probe(dir, None),
        #[cfg(feature = "cuda")]
        crate::Device::Cuda { ordinal, compute } => {
            crate::cuda::Cuda::open(ordinal, compute)?.profile_at(dir)
        }
        #[cfg(not(feature = "cuda"))]
        crate::Device::Cuda { .. } => {
            return Err(crate::Error::Unsupported(
                "CUDA support is not enabled".into(),
            ));
        }
    };
    if !profile.is_valid() {
        return Err(crate::Error::Device(
            "hardware bandwidth measurement failed".into(),
        ));
    }
    Ok(profile.to_json())
}

/// Optional GPU probe callback so `machine.rs` stays CUDA-feature agnostic.
pub(crate) struct GpuProbeSpec<'a> {
    pub(crate) gpu_name: &'a str,
    pub(crate) vram_total_mib: u64,
    pub(crate) probe: &'a dyn Fn() -> crate::Result<(f64, f64, f64)>,
}

/// Resolves the default persistent cache directory (`~/.local/share/inference/cache`
/// on Linux/Unix, `%LOCALAPPDATA%\inference\cache` on Windows).
pub(crate) fn default_cache_dir() -> PathBuf {
    if let Ok(explicit) = std::env::var("INFERENCE_CACHE_DIR")
        && !explicit.trim().is_empty()
    {
        return PathBuf::from(explicit);
    }
    #[cfg(windows)]
    if let Ok(local) = std::env::var("LOCALAPPDATA")
        && !local.trim().is_empty()
    {
        return PathBuf::from(local).join("inference").join("cache");
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("inference")
            .join("cache");
    }
    std::env::temp_dir().join("inference-cache")
}

impl MachineProfile {
    /// Loads a matching cached profile from `cache_dir/machine_profile.json` or
    /// runs a fast (< 1 s) hardware probe and caches the result atomically.
    pub(crate) fn load_or_probe(cache_dir: &Path, gpu: Option<GpuProbeSpec<'_>>) -> Self {
        let gpu_name = gpu.as_ref().map_or("cpu-only", |g| g.gpu_name);
        let vram_total_mib = gpu.as_ref().map_or(0, |g| g.vram_total_mib);
        let dir_key = cache_dir.to_string_lossy().into_owned();
        let path = cache_dir.join(PROFILE_FILENAME);

        if let Some(cached) = Self::try_load(&path)
            && cached.schema_version == PROFILE_SCHEMA_VERSION
            && cached.gpu_name == gpu_name
            && cached.vram_total_mib == vram_total_mib
            && cached.cache_dir == dir_key
            && cached.is_valid()
        {
            return cached;
        }

        let (vram_d2d_gb_s, pcie_h2d_gb_s, pcie_d2h_gb_s) = gpu
            .and_then(|g| (g.probe)().ok())
            .unwrap_or((0.0, 0.0, 0.0));
        let host_ram_gb_s = probe_host_ram_gb_s();
        let (nvme_seq_read_gb_s, nvme_rand64k_read_gb_s) = probe_disk_gb_s(cache_dir);

        let r3 = |v: f64| (v * 1000.0).round() / 1000.0;
        let profile = Self {
            schema_version: PROFILE_SCHEMA_VERSION,
            gpu_name: gpu_name.to_owned(),
            vram_total_mib,
            cache_dir: dir_key,
            vram_d2d_gb_s: r3(vram_d2d_gb_s),
            pcie_h2d_gb_s: r3(pcie_h2d_gb_s),
            pcie_d2h_gb_s: r3(pcie_d2h_gb_s),
            host_ram_gb_s: r3(host_ram_gb_s),
            nvme_seq_read_gb_s: r3(nvme_seq_read_gb_s),
            nvme_rand64k_read_gb_s: r3(nvme_rand64k_read_gb_s),
        };
        let _ = profile.save_atomic(&path);
        profile
    }

    pub(crate) fn is_valid(&self) -> bool {
        let ok_pos = |v: f64| v.is_finite() && v > 0.01;
        let ok_nonneg = |v: f64| v.is_finite() && v >= 0.0;
        ok_pos(self.host_ram_gb_s)
            && ok_pos(self.nvme_seq_read_gb_s)
            && ok_pos(self.nvme_rand64k_read_gb_s)
            && (self.vram_total_mib == 0
                || (ok_pos(self.vram_d2d_gb_s)
                    && ok_pos(self.pcie_h2d_gb_s)
                    && ok_pos(self.pcie_d2h_gb_s)))
            && ok_nonneg(self.vram_d2d_gb_s)
    }

    /// Predicts per-token decode transfer latency (ms) from measured bandwidths.
    #[allow(dead_code)]
    pub(crate) fn predict_decode_transfer_ms(
        &self,
        moe_h2d_bytes: usize,
        kv_gather_bytes: usize,
        kv_on_ssd: bool,
        ple_disk_bytes: usize,
    ) -> f64 {
        let pcie = self.pcie_h2d_gb_s.max(1.0);
        let ram = self.host_ram_gb_s.max(1.0);
        let rand_disk = self.nvme_rand64k_read_gb_s.max(0.1);
        let moe_ms = (moe_h2d_bytes as f64) / (pcie * 1e6);
        let kv_ms = if kv_on_ssd {
            (kv_gather_bytes as f64) / (rand_disk * 1e6) + (kv_gather_bytes as f64) / (pcie * 1e6)
        } else {
            (kv_gather_bytes as f64) / (ram * 1e6) + (kv_gather_bytes as f64) / (pcie * 1e6)
        };
        let ple_ms = (ple_disk_bytes as f64) / (rand_disk * 1e6);
        moe_ms + kv_ms + ple_ms
    }

    pub(crate) fn to_json(&self) -> String {
        format!(
            "{{\n  \"schema_version\": {},\n  \"gpu_name\": {},\n  \"vram_total_mib\": {},\n  \"cache_dir\": {},\n  \"vram_d2d_gb_s\": {:.3},\n  \"pcie_h2d_gb_s\": {:.3},\n  \"pcie_d2h_gb_s\": {:.3},\n  \"host_ram_gb_s\": {:.3},\n  \"nvme_seq_read_gb_s\": {:.3},\n  \"nvme_rand64k_read_gb_s\": {:.3}\n}}\n",
            self.schema_version,
            json::quote(&self.gpu_name),
            self.vram_total_mib,
            json::quote(&self.cache_dir),
            self.vram_d2d_gb_s,
            self.pcie_h2d_gb_s,
            self.pcie_d2h_gb_s,
            self.host_ram_gb_s,
            self.nvme_seq_read_gb_s,
            self.nvme_rand64k_read_gb_s,
        )
    }

    pub(crate) fn parse_json(text: &str) -> Option<Self> {
        let root = json::parse(text).ok()?;
        let num_u32 = |k: &str| root.get(k)?.number().ok()?.parse::<u32>().ok();
        let num_u64 = |k: &str| root.get(k)?.number().ok()?.parse::<u64>().ok();
        let num_f64 = |k: &str| root.get(k)?.number().ok()?.parse::<f64>().ok();
        let text_f = |k: &str| match root.get(k)? {
            json::Value::String(s) => Some(s.clone()),
            _ => None,
        };
        Some(Self {
            schema_version: num_u32("schema_version")?,
            gpu_name: text_f("gpu_name")?,
            vram_total_mib: num_u64("vram_total_mib")?,
            cache_dir: text_f("cache_dir")?,
            vram_d2d_gb_s: num_f64("vram_d2d_gb_s")?,
            pcie_h2d_gb_s: num_f64("pcie_h2d_gb_s")?,
            pcie_d2h_gb_s: num_f64("pcie_d2h_gb_s")?,
            host_ram_gb_s: num_f64("host_ram_gb_s")?,
            nvme_seq_read_gb_s: num_f64("nvme_seq_read_gb_s")?,
            nvme_rand64k_read_gb_s: num_f64("nvme_rand64k_read_gb_s")?,
        })
    }

    fn try_load(path: &Path) -> Option<Self> {
        let mut text = String::new();
        fs::File::open(path)
            .ok()?
            .take(16384)
            .read_to_string(&mut text)
            .ok()?;
        Self::parse_json(&text)
    }

    fn save_atomic(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
        let mut out = OpenOptions::new().create_new(true).write(true).open(&tmp)?;
        let result = out.write_all(self.to_json().as_bytes());
        drop(out);
        let result = result.and_then(|_| fs::rename(&tmp, path));
        if result.is_err() {
            let _ = fs::remove_file(tmp);
        }
        result
    }
}

fn probe_host_ram_gb_s() -> f64 {
    const BYTES: usize = 16 << 20;
    const REPS: usize = 4;
    let src = vec![0x5a_u8; BYTES];
    let mut dst = vec![0_u8; BYTES];
    dst.copy_from_slice(&src);
    let t0 = Instant::now();
    for _ in 0..REPS {
        dst.copy_from_slice(&src);
        std::hint::black_box(dst[0]);
    }
    let secs = t0.elapsed().as_secs_f64().max(1e-6);
    (BYTES * 2 * REPS) as f64 / (secs * 1e9)
}

fn probe_disk_gb_s(cache_dir: &Path) -> (f64, f64) {
    const TOTAL: usize = 8 << 20;
    const BLOCK: usize = 64 << 10;
    if fs::create_dir_all(cache_dir).is_err() {
        return (1.0, 0.5);
    }
    let probe = cache_dir.join(format!(".bw_probe_{}.tmp", std::process::id()));
    let payload = vec![0xa5_u8; BLOCK];
    let Ok(mut f) = OpenOptions::new().create_new(true).write(true).open(&probe) else {
        return (0.0, 0.0);
    };
    let write_ok = (|| -> std::io::Result<()> {
        for _ in 0..(TOTAL / BLOCK) {
            f.write_all(&payload)?;
        }
        f.flush()
    })()
    .is_ok();
    drop(f);
    if !write_ok {
        let _ = fs::remove_file(&probe);
        return (1.0, 0.5);
    }

    let mut buf = vec![0_u8; BLOCK];
    let seq_gb_s = OpenOptions::new()
        .read(true)
        .open(&probe)
        .ok()
        .map(|mut f| {
            let t0 = Instant::now();
            let mut got = 0_usize;
            while let Ok(n) = f.read(&mut buf) {
                if n == 0 {
                    break;
                }
                got += n;
            }
            let secs = t0.elapsed().as_secs_f64().max(1e-6);
            got as f64 / (secs * 1e9)
        })
        .unwrap_or(1.0);

    let rand_gb_s = OpenOptions::new()
        .read(true)
        .open(&probe)
        .ok()
        .map(|f| {
            let n_blocks = TOTAL / BLOCK;
            let t0 = Instant::now();
            let mut got = 0_usize;
            for step in 0..64 {
                let idx = (step * 37 + 13) % n_blocks;
                let off = (idx * BLOCK) as u64;
                if read_exact_at(&f, &mut buf, off).is_ok() {
                    got += BLOCK;
                }
            }
            let secs = t0.elapsed().as_secs_f64().max(1e-6);
            got as f64 / (secs * 1e9)
        })
        .unwrap_or(0.5);

    let _ = fs::remove_file(&probe);
    (seq_gb_s.clamp(0.05, 16.0), rand_gb_s.clamp(0.05, 16.0))
}

fn read_exact_at(file: &fs::File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0;
        while done < buf.len() {
            let n = file.seek_read(&mut buf[done..], offset + done as u64)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "short read",
                ));
            }
            done += n;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn machine_profile_round_trips_and_recovers_from_corrupt_cache() {
        let dir = std::env::temp_dir().join(format!("inf_mp_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let p1 = MachineProfile::load_or_probe(&dir, None);
        assert!(p1.is_valid());
        assert_eq!(p1.gpu_name, "cpu-only");

        // Second call hits cache identically.
        let p2 = MachineProfile::load_or_probe(&dir, None);
        assert_eq!(p1, p2);

        // Corrupt cache file triggers clean re-probe without error.
        fs::write(dir.join(PROFILE_FILENAME), "{corrupt").unwrap();
        let p3 = MachineProfile::load_or_probe(&dir, None);
        assert!(p3.is_valid());

        // Predict transfer math is finite and reflects SSD vs RAM latency.
        let ram_ms = p3.predict_decode_transfer_ms(0, 12 << 20, false, 0);
        let ssd_ms = p3.predict_decode_transfer_ms(0, 12 << 20, true, 0);
        assert!(ram_ms.is_finite() && ssd_ms.is_finite() && ram_ms > 0.0 && ssd_ms > 0.0);

        let _ = fs::remove_dir_all(&dir);
    }
}
