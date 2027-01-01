//! Probe the selected device for capacity and placement measurements.
use crate::placement::machine::MachineProfile;
use std::{fs, path::Path};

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
