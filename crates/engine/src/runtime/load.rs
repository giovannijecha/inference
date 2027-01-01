//! Bind verified weights to runtime configuration and persistent storage.
use super::{LoadOptions, Model};
use crate::{CpuConfig, CpuKernel, Device, Error, Result, cpu::Cpu, format::loader::Checkpoint};
use std::path::Path;

impl Model {
    /// Loads a supported local checkpoint with the scalar CPU reference.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::load_with_kernel(path, CpuKernel::Scalar)
    }

    /// Loads a supported checkpoint with an explicit CPU projection kernel.
    pub fn load_with_kernel(path: impl AsRef<Path>, kernel: CpuKernel) -> Result<Self> {
        Self::load_on(path, Device::Cpu(kernel))
    }

    /// Loads a CPU model with an explicit bounded compute team.
    pub fn load_cpu(path: impl AsRef<Path>, config: CpuConfig) -> Result<Self> {
        Self::load_cpu_configured(path, config, LoadOptions::default())
    }

    /// Keep CPU team selection independent of context and placement settings.
    pub fn load_cpu_configured(
        path: impl AsRef<Path>,
        config: CpuConfig,
        options: LoadOptions,
    ) -> Result<Self> {
        let cpu = Cpu::configured(config)?;
        Self::load_impl(path, Device::Cpu(cpu.kernel()), Some(cpu), options)
    }

    /// Loads on the selected device. Placement never falls back implicitly.
    pub fn load_on(path: impl AsRef<Path>, device: Device) -> Result<Self> {
        Self::load_impl(path, device, None, LoadOptions::default())
    }

    /// Loads on the selected device with explicit placement options (context & host cache).
    pub fn load_on_configured(
        path: impl AsRef<Path>,
        device: Device,
        options: LoadOptions,
    ) -> Result<Self> {
        Self::load_impl(path, device, None, options)
    }

    fn load_impl(
        path: impl AsRef<Path>,
        device: Device,
        cpu: Option<Cpu>,
        options: LoadOptions,
    ) -> Result<Self> {
        #[cfg(not(feature = "cuda"))]
        if matches!(device, Device::Cuda { .. }) {
            return Err(Error::unsupported("this build has no CUDA feature"));
        }
        if let Device::Cpu(kernel) = device
            && !kernel.is_available()
        {
            return Err(Error::unsupported(format!(
                "CPU kernel {kernel:?} on this CPU"
            )));
        }
        let fingerprint = super::disk_prefix::compute_model_fingerprint(path.as_ref())?;
        let disk_cache = if matches!(device, Device::Cuda { .. }) {
            super::disk_prefix::open_disk_cache(&options)?
        } else {
            None
        };

        let loaded = crate::arch::load::Loaded::bind(
            Checkpoint::open(path.as_ref())?,
            device,
            cpu,
            options,
        )?;
        Ok(Self {
            network: loaded.network,
            tokenizer: loaded.tokenizer,
            chat_template: loaded.chat_template,
            default_id: loaded.default_id,
            placement: loaded.placement,
            profile: loaded.profile,
            model_fingerprint: fingerprint,
            disk_cache,
            speculation: loaded.speculation,
            logits_pool: std::sync::Mutex::new(Vec::new()),
        })
    }
}

#[test]
fn service_ceiling_charges_earlier_device_allocations() {
    let mut options = LoadOptions::default();
    assert_eq!(options.remaining_device_budget(10), None);
    options.resident_vram_bytes = Some(100);
    assert_eq!(options.remaining_device_budget(20), Some(80));
    assert_eq!(options.remaining_device_budget(110), Some(0));
    options.vram_budget_bytes = Some(60);
    assert_eq!(options.remaining_device_budget(20), Some(60));
}
