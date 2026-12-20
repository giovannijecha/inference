//! Load only the system CUDA driver, never a runtime inference dependency.

use std::ffi::{CStr, c_void};

use crate::{Error, Result};

pub(in crate::cuda) struct Library(usize);

impl Library {
    pub(in crate::cuda) fn open() -> Result<Self> {
        #[cfg(windows)]
        let name: Vec<u16> = "nvcuda.dll".encode_utf16().chain([0]).collect();
        #[cfg(windows)]
        // SAFETY: a terminated constant system DLL name and system-only search.
        let raw = unsafe { LoadLibraryExW(name.as_ptr(), std::ptr::null_mut(), 0x800) };
        #[cfg(target_os = "linux")]
        // SAFETY: a terminated name; RTLD_NOW, RTLD_LOCAL.
        let raw = unsafe { dlopen(c"libcuda.so.1".as_ptr(), 2) };
        if raw.is_null() {
            return Err(Error::unsupported("CUDA system driver is not available"));
        }
        Ok(Self(raw as usize))
    }

    pub(in crate::cuda) fn symbol(&self, name: &CStr) -> Result<*mut c_void> {
        #[cfg(windows)]
        // SAFETY: self owns a loaded module and name is NUL-terminated.
        let raw = unsafe { GetProcAddress(self.0 as *mut c_void, name.as_ptr()) };
        #[cfg(target_os = "linux")]
        // SAFETY: self owns a loaded module and name is NUL-terminated.
        let raw = unsafe { dlsym(self.0 as *mut c_void, name.as_ptr()) };
        if raw.is_null() {
            return Err(Error::unsupported(format!(
                "CUDA driver lacks {}",
                name.to_string_lossy()
            )));
        }
        Ok(raw)
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        #[cfg(windows)]
        // SAFETY: exactly one release for this owned library handle.
        unsafe {
            FreeLibrary(self.0 as *mut c_void);
        }
        #[cfg(target_os = "linux")]
        // SAFETY: exactly one release for this owned library handle.
        unsafe {
            dlclose(self.0 as *mut c_void);
        }
    }
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const std::ffi::c_char) -> *mut c_void;
    fn FreeLibrary(module: *mut c_void) -> i32;
}

#[cfg(target_os = "linux")]
#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(name: *const std::ffi::c_char, flags: i32) -> *mut c_void;
    fn dlsym(module: *mut c_void, name: *const std::ffi::c_char) -> *mut c_void;
    fn dlclose(module: *mut c_void) -> i32;
}
