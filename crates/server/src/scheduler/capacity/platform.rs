//! Native available physical memory; no global system settings are changed.

use std::io;

pub(super) fn host_headroom(context: usize, total: usize) -> usize {
    let ordinary = (total / 20).max(512 * 1024 * 1024);
    if context <= 4096 {
        return ordinary;
    }
    #[cfg(windows)]
    let floor = 3 * 1024 * 1024 * 1024;
    #[cfg(target_os = "linux")]
    let floor = if std::fs::read_to_string("/proc/sys/kernel/osrelease")
        .is_ok_and(|release| release.to_ascii_lowercase().contains("microsoft"))
    {
        1536 * 1024 * 1024
    } else {
        0
    };
    #[cfg(not(any(windows, target_os = "linux")))]
    let floor = 0;
    ordinary.max(floor)
}

#[cfg(windows)]
pub(crate) fn host_memory() -> io::Result<(usize, usize)> {
    #[repr(C)]
    #[derive(Default)]
    struct Status {
        length: u32,
        load: u32,
        total: u64,
        available: u64,
        total_pagefile: u64,
        available_pagefile: u64,
        total_virtual: u64,
        available_virtual: u64,
        available_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(status: *mut Status) -> i32;
    }
    let mut status = Status {
        length: size_of::<Status>() as u32,
        ..Status::default()
    };
    // SAFETY: Status has the MEMORYSTATUSEX C layout and initialized length.
    if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok((
        usize::try_from(status.total).map_err(io::Error::other)?,
        usize::try_from(status.available).map_err(io::Error::other)?,
    ))
}

#[cfg(target_os = "linux")]
pub(crate) fn host_memory() -> io::Result<(usize, usize)> {
    let info = std::fs::read_to_string("/proc/meminfo")?;
    let read = |name: &str| -> io::Result<usize> {
        info.lines()
            .find_map(|line| {
                let value = line.strip_prefix(name)?;
                let mut fields = value.split_whitespace();
                let value = fields.next()?.parse::<usize>().ok()?;
                (fields.next()? == "kB").then_some(())?;
                value.checked_mul(1024)
            })
            .ok_or_else(|| io::Error::other("missing native memory field"))
    };
    Ok((read("MemTotal:")?, read("MemAvailable:")?))
}

#[cfg(target_os = "linux")]
pub(super) fn process_rss() -> Option<usize> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status.lines().find_map(|line| {
        let value = line.strip_prefix("VmRSS:")?;
        let mut fields = value.split_whitespace();
        let kb = fields.next()?.parse::<usize>().ok()?;
        (fields.next()? == "kB").then_some(())?;
        kb.checked_mul(1024)
    })
}

#[cfg(not(target_os = "linux"))]
pub(super) fn process_rss() -> Option<usize> {
    None
}

#[cfg(not(any(windows, target_os = "linux")))]
pub(crate) fn host_memory() -> io::Result<(usize, usize)> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "host memory accounting requires Windows or Linux",
    ))
}
