//! Process-scoped measurements. No system-wide settings or cache eviction.

use std::io;

pub(super) struct Memory {
    pub resident: u64,
    pub peak_resident: u64,
}

#[cfg(windows)]
mod platform {
    use super::{Memory, io};
    use std::{ffi::c_void, ptr::NonNull};

    type Handle = *mut c_void;
    const QUERY_INFORMATION: u32 = 0x0400;
    const VM_READ: u32 = 0x0010;

    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        size: u32,
        faults: u32,
        peak_working_set: usize,
        working_set: usize,
        peak_paged_pool: usize,
        paged_pool: usize,
        peak_nonpaged_pool: usize,
        nonpaged_pool: usize,
        pagefile: usize,
        peak_pagefile: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> Handle;
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> Handle;
        fn CloseHandle(handle: Handle) -> i32;
        fn SetProcessAffinityMask(process: Handle, mask: usize) -> i32;
        fn GetProcessAffinityMask(
            process: Handle,
            process_mask: *mut usize,
            system_mask: *mut usize,
        ) -> i32;
    }

    #[link(name = "psapi")]
    unsafe extern "system" {
        fn GetProcessMemoryInfo(process: Handle, data: *mut Counters, len: u32) -> i32;
    }

    struct Process(NonNull<c_void>);

    impl Process {
        fn open(pid: u32) -> io::Result<Self> {
            // SAFETY: this requests a local process handle without inheriting it.
            let handle = unsafe { OpenProcess(QUERY_INFORMATION | VM_READ, 0, pid) };
            NonNull::new(handle)
                .map(Self)
                .ok_or_else(io::Error::last_os_error)
        }
    }

    impl Drop for Process {
        fn drop(&mut self) {
            // SAFETY: this guard owns exactly one successful OpenProcess handle.
            unsafe { CloseHandle(self.0.as_ptr()) };
        }
    }

    fn mask(cpu: usize) -> io::Result<usize> {
        if cpu >= usize::BITS as usize {
            return Err(io::Error::other(
                "CPU index exceeds the primary processor group",
            ));
        }
        Ok(1_usize << cpu)
    }

    pub(super) fn pin(cpu: usize) -> io::Result<()> {
        let mask = mask(cpu)?;
        // SAFETY: the pseudo handle is valid for this process and not closed.
        if unsafe { SetProcessAffinityMask(GetCurrentProcess(), mask) } == 0 {
            return Err(io::Error::last_os_error());
        }
        verify(std::process::id(), cpu)
    }

    pub(super) fn verify(pid: u32, cpu: usize) -> io::Result<()> {
        let process = Process::open(pid)?;
        let (mut current, mut system) = (0, 0);
        // SAFETY: valid local process handle and two initialized output slots.
        if unsafe { GetProcessAffinityMask(process.0.as_ptr(), &mut current, &mut system) } == 0 {
            return Err(io::Error::last_os_error());
        }
        if current != mask(cpu)? {
            return Err(io::Error::other(format!(
                "process {pid} is not pinned to logical CPU {cpu}"
            )));
        }
        Ok(())
    }

    pub(super) fn memory(pid: u32) -> io::Result<Memory> {
        let process = Process::open(pid)?;
        let len = size_of::<Counters>() as u32;
        let mut counters = Counters {
            size: len,
            ..Counters::default()
        };
        // SAFETY: the C layout and byte count match PROCESS_MEMORY_COUNTERS.
        if unsafe { GetProcessMemoryInfo(process.0.as_ptr(), &mut counters, len) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Memory {
            resident: counters.working_set as u64,
            peak_resident: counters.peak_working_set as u64,
        })
    }
}

#[cfg(target_os = "linux")]
mod platform {
    use super::{Memory, io};
    use std::fs;

    type Mask = [usize; 1024 / usize::BITS as usize];
    unsafe extern "C" {
        fn sched_setaffinity(pid: i32, len: usize, mask: *const Mask) -> i32;
        fn sched_getaffinity(pid: i32, len: usize, mask: *mut Mask) -> i32;
    }

    fn mask(cpu: usize) -> io::Result<Mask> {
        if cpu >= 1024 {
            return Err(io::Error::other("CPU index exceeds the mask capacity"));
        }
        let mut mask = Mask::default();
        let bits = usize::BITS as usize;
        mask[cpu / bits] = 1 << (cpu % bits);
        Ok(mask)
    }

    pub(super) fn pin(cpu: usize) -> io::Result<()> {
        let mask = mask(cpu)?;
        // SAFETY: Linux reads exactly the supplied bitmap bytes; PID 0 is this thread.
        if unsafe { sched_setaffinity(0, size_of::<Mask>(), &mask) } != 0 {
            return Err(io::Error::last_os_error());
        }
        verify(std::process::id(), cpu)
    }

    pub(super) fn verify(pid: u32, cpu: usize) -> io::Result<()> {
        let mut current = Mask::default();
        // SAFETY: Linux writes at most the supplied bitmap bytes into current.
        if unsafe { sched_getaffinity(pid as i32, size_of::<Mask>(), &mut current) } != 0 {
            return Err(io::Error::last_os_error());
        }
        if current != mask(cpu)? {
            return Err(io::Error::other(format!(
                "process {pid} is not pinned to logical CPU {cpu}"
            )));
        }
        Ok(())
    }

    pub(super) fn memory(pid: u32) -> io::Result<Memory> {
        let status = fs::read_to_string(format!("/proc/{pid}/status"))?;
        let read = |key| -> io::Result<u64> {
            let value = status
                .lines()
                .find_map(|line| line.strip_prefix(key))
                .and_then(|line| line.split_whitespace().next())
                .and_then(|value| value.parse::<u64>().ok())
                .and_then(|kb| kb.checked_mul(1024));
            value.ok_or_else(|| {
                io::Error::other(format!("missing or invalid {key} in /proc/{pid}/status"))
            })
        };
        Ok(Memory {
            resident: read("VmRSS:")?,
            peak_resident: read("VmHWM:")?,
        })
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
mod platform {
    use super::{Memory, io};

    pub(super) fn pin(_: usize) -> io::Result<()> {
        Err(unsupported())
    }
    pub(super) fn verify(_: u32, _: usize) -> io::Result<()> {
        Err(unsupported())
    }
    pub(super) fn memory(_: u32) -> io::Result<Memory> {
        Err(unsupported())
    }

    fn unsupported() -> io::Error {
        io::Error::new(
            io::ErrorKind::Unsupported,
            "CPU bench measurements require Windows or Linux",
        )
    }
}

pub(super) fn pin(cpu: usize) -> io::Result<()> {
    platform::pin(cpu)
}
pub(super) fn verify(pid: u32, cpu: usize) -> io::Result<()> {
    platform::verify(pid, cpu)
}
pub(super) fn memory(pid: u32) -> io::Result<Memory> {
    platform::memory(pid)
}
