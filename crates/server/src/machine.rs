//! Bound optional configuration ceilings by the workstation's live capacity.
use inference_engine::Device;
use std::{io, path::Path};

#[derive(Debug, Clone, Copy)]
pub struct MachineLimits {
    pub host_mib: usize,
    pub vram_mib: usize,
    pub disk_mib: usize,
    pub cache_mib: usize,
    pub max_active: usize,
    pub max_pending: usize,
    pub max_batch: usize,
    pub workspace_mib: usize,
}

pub fn machine_limits(device: Device, dir: &Path) -> io::Result<MachineLimits> {
    let (total, available) = crate::scheduler::capacity::host_memory()?;
    let gpu = inference_engine::device_capacity(device).map_err(io::Error::other)?;
    let free = disk_free_bytes(dir)?;
    plan(
        total >> 20,
        available >> 20,
        gpu.map(|m| m.free >> 20),
        (free >> 20) as usize,
    )
}

fn plan(total: usize, free: usize, gpu: Option<usize>, disk: usize) -> io::Result<MachineLimits> {
    let host_mib = free.saturating_sub((total / 20).max(512));
    let vram_mib = gpu.unwrap_or_default().saturating_sub(1024);
    if host_mib == 0 || (gpu.is_some() && vram_mib == 0) {
        return Err(io::Error::other(
            "insufficient free memory after reserving system headroom",
        ));
    }
    let disk_mib = disk.saturating_sub((disk / 20).max(1024));
    let capacity = if gpu.is_some() { vram_mib } else { host_mib };
    let max_active = (capacity / 2048).clamp(1, 16);
    Ok(MachineLimits {
        host_mib,
        vram_mib,
        disk_mib,
        cache_mib: (disk_mib / 4).min(51200),
        max_active,
        max_pending: (max_active * 4).min(64),
        max_batch: if gpu.is_some() {
            max_active
        } else {
            max_active.min(2)
        },
        workspace_mib: (capacity * 3 / 4).clamp(1, 16384),
    })
}

/// Free bytes accessible to the current account on the containing volume.
#[cfg(windows)]
pub fn disk_free_bytes(path: &Path) -> io::Result<u64> {
    use std::{os::windows::ffi::OsStrExt, ptr::null_mut};
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetDiskFreeSpaceExW(
            path: *const u16,
            available: *mut u64,
            total: *mut u64,
            free: *mut u64,
        ) -> i32;
    }
    let path: Vec<_> = path
        .canonicalize()?
        .as_os_str()
        .encode_wide()
        .chain([0])
        .collect();
    let mut available = 0;
    // SAFETY: NUL-terminated native path and writable output live through the call.
    if unsafe { GetDiskFreeSpaceExW(path.as_ptr(), &mut available, null_mut(), null_mut()) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(available)
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub fn disk_free_bytes(path: &Path) -> io::Result<u64> {
    use std::{
        ffi::{CString, c_char},
        os::unix::ffi::OsStrExt,
    };
    #[repr(C)]
    #[derive(Default)]
    struct Volume {
        block_size: u64,
        fragment_size: u64,
        blocks: u64,
        free: u64,
        available: u64,
        file_counts: [u64; 3],
        fs_id: u64,
        flags: u64,
        max_name: u64,
        reserved: [u32; 6],
    }
    unsafe extern "C" {
        fn statvfs(path: *const c_char, volume: *mut Volume) -> i32;
    }
    let path = CString::new(path.as_os_str().as_bytes())?;
    let mut volume = Volume::default();
    // SAFETY: Linux LP64 statvfs layout, initialized storage and a live C string.
    if unsafe { statvfs(path.as_ptr(), &mut volume) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(volume.fragment_size.saturating_mul(volume.available))
}

#[cfg(not(any(windows, all(target_os = "linux", target_pointer_width = "64"))))]
pub fn disk_free_bytes(_: &Path) -> io::Result<u64> {
    Err(io::Error::other(
        "disk planning requires Windows or 64-bit Linux",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn headroom_and_small_volumes() {
        let m = plan(16384, 12000, Some(11500), 1024).unwrap();
        assert_eq!(m.vram_mib, 10476);
        assert_eq!(m.cache_mib, 0);
        assert_eq!(m.max_batch, 5);
        assert!(plan(16384, 12000, Some(1024), 5000).is_err());
        assert!(plan(16384, 1, None, 5000).is_err());
        assert!(disk_free_bytes(Path::new(".")).is_ok());
    }
}
