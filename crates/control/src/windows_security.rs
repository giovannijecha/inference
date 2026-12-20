//! Owner-only Windows file creation and ACL validation through native APIs.

#![cfg(windows)]

use std::{
    ffi::c_void,
    fs::File,
    io::{self, Write},
    os::windows::{ffi::OsStrExt, io::FromRawHandle},
    path::Path,
    ptr,
};

type Handle = *mut c_void;
const TOKEN_QUERY: u32 = 8;
const TOKEN_USER: u32 = 1;
const DACL_SECURITY_INFORMATION: u32 = 4;
const GENERIC_WRITE: u32 = 0x4000_0000;
const CREATE_NEW: u32 = 1;
const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;

#[repr(C)]
struct SecurityAttributes {
    length: u32,
    descriptor: *mut c_void,
    inherit: i32,
}
#[repr(C)]
struct SidAndAttributes {
    sid: *mut c_void,
    attributes: u32,
}

#[link(name = "advapi32")]
unsafe extern "system" {
    fn OpenProcessToken(process: Handle, access: u32, token: *mut Handle) -> i32;
    fn GetTokenInformation(
        token: Handle,
        class: u32,
        buffer: *mut c_void,
        len: u32,
        needed: *mut u32,
    ) -> i32;
    fn ConvertSidToStringSidW(sid: *mut c_void, text: *mut *mut u16) -> i32;
    fn ConvertStringSecurityDescriptorToSecurityDescriptorW(
        text: *const u16,
        revision: u32,
        descriptor: *mut *mut c_void,
        len: *mut u32,
    ) -> i32;
    fn GetFileSecurityW(
        path: *const u16,
        info: u32,
        buffer: *mut c_void,
        len: u32,
        needed: *mut u32,
    ) -> i32;
    fn ConvertSecurityDescriptorToStringSecurityDescriptorW(
        descriptor: *mut c_void,
        revision: u32,
        info: u32,
        text: *mut *mut u16,
        len: *mut u32,
    ) -> i32;
}
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentProcess() -> Handle;
    fn CloseHandle(handle: Handle) -> i32;
    fn LocalFree(pointer: Handle) -> Handle;
    fn CreateDirectoryW(path: *const u16, attributes: *mut SecurityAttributes) -> i32;
    fn CreateFileW(
        path: *const u16,
        access: u32,
        share: u32,
        attributes: *mut SecurityAttributes,
        disposition: u32,
        flags: u32,
        template: Handle,
    ) -> Handle;
}

struct Descriptor(*mut c_void);
impl Drop for Descriptor {
    fn drop(&mut self) {
        unsafe {
            LocalFree(self.0);
        }
    }
}

pub(super) fn private_dir(path: &Path) -> io::Result<()> {
    if path.exists() {
        return check_private(path);
    }
    let parent = path
        .parent()
        .ok_or_else(|| io::Error::other("directory has no parent"))?;
    if !parent.exists() {
        std::fs::create_dir_all(parent)?;
    }
    let descriptor = descriptor()?;
    let mut attributes = SecurityAttributes {
        length: std::mem::size_of::<SecurityAttributes>() as u32,
        descriptor: descriptor.0,
        inherit: 0,
    };
    let path = wide_path(path);
    // SAFETY: NUL-terminated path and live SECURITY_ATTRIBUTES/descriptor.
    if unsafe { CreateDirectoryW(path.as_ptr(), &mut attributes) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

pub(super) fn create_private(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let descriptor = descriptor()?;
    let mut attributes = SecurityAttributes {
        length: std::mem::size_of::<SecurityAttributes>() as u32,
        descriptor: descriptor.0,
        inherit: 0,
    };
    let path_wide = wide_path(path);
    // SAFETY: NUL-terminated path and live SECURITY_ATTRIBUTES/descriptor.
    let handle = unsafe {
        CreateFileW(
            path_wide.as_ptr(),
            GENERIC_WRITE,
            0,
            &mut attributes,
            CREATE_NEW,
            FILE_ATTRIBUTE_NORMAL,
            ptr::null_mut(),
        )
    };
    if handle as isize == -1 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: CreateFileW returned a unique owned handle.
    let mut file = unsafe { File::from_raw_handle(handle) };
    if let Err(error) = file.write_all(bytes).and_then(|_| file.sync_all()) {
        drop(file);
        let _ = std::fs::remove_file(path);
        return Err(error);
    }
    Ok(())
}

pub(super) fn check_private(path: &Path) -> io::Result<()> {
    let path = wide_path(path);
    let mut needed = 0u32;
    // SAFETY: sizing query uses null output and a valid path.
    unsafe {
        GetFileSecurityW(
            path.as_ptr(),
            DACL_SECURITY_INFORMATION,
            ptr::null_mut(),
            0,
            &mut needed,
        );
    }
    if needed == 0 {
        return Err(io::Error::last_os_error());
    }
    let mut security = vec![0u8; needed as usize];
    // SAFETY: allocated buffer is large enough for the returned descriptor.
    if unsafe {
        GetFileSecurityW(
            path.as_ptr(),
            DACL_SECURITY_INFORMATION,
            security.as_mut_ptr().cast(),
            needed,
            &mut needed,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    let mut text = ptr::null_mut();
    let mut len = 0;
    // SAFETY: descriptor buffer is valid, text pointer is writable.
    if unsafe {
        ConvertSecurityDescriptorToStringSecurityDescriptorW(
            security.as_mut_ptr().cast(),
            1,
            DACL_SECURITY_INFORMATION,
            &mut text,
            &mut len,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    let actual =
        unsafe { String::from_utf16_lossy(std::slice::from_raw_parts(text, len as usize)) };
    let actual = actual.trim_end_matches('\0');
    unsafe {
        LocalFree(text.cast());
    }
    let sid = current_sid()?;
    let expected = format!("D:P(A;;FA;;;{sid})(A;;FA;;;SY)");
    let expected_reverse = format!("D:P(A;;FA;;;SY)(A;;FA;;;{sid})");
    if actual != expected && actual != expected_reverse {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "file ACL is not restricted to its owner and SYSTEM",
        ));
    }
    Ok(())
}

fn descriptor() -> io::Result<Descriptor> {
    let sddl = format!("D:P(A;;FA;;;{})(A;;FA;;;SY)", current_sid()?);
    let wide: Vec<u16> = sddl.encode_utf16().chain([0]).collect();
    let mut ptr = ptr::null_mut();
    // SAFETY: valid NUL-terminated SDDL and writable descriptor pointer.
    if unsafe {
        ConvertStringSecurityDescriptorToSecurityDescriptorW(
            wide.as_ptr(),
            1,
            &mut ptr,
            ptr::null_mut(),
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(Descriptor(ptr))
}

fn current_sid() -> io::Result<String> {
    let mut token = ptr::null_mut();
    // SAFETY: GetCurrentProcess returns a process pseudohandle and output is writable.
    if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let result = (|| {
        let mut needed = 0u32;
        // SAFETY: sizing query uses null output and a valid token.
        unsafe {
            GetTokenInformation(token, TOKEN_USER, ptr::null_mut(), 0, &mut needed);
        }
        if needed == 0 {
            return Err(io::Error::last_os_error());
        }
        let mut data = vec![0u8; needed as usize];
        // SAFETY: allocated buffer is large enough for TOKEN_USER.
        if unsafe {
            GetTokenInformation(
                token,
                TOKEN_USER,
                data.as_mut_ptr().cast(),
                needed,
                &mut needed,
            )
        } == 0
        {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: TOKEN_USER begins with SID_AND_ATTRIBUTES.
        let sid = unsafe { (*(data.as_ptr().cast::<SidAndAttributes>())).sid };
        let mut text = ptr::null_mut();
        // SAFETY: SID is valid while TOKEN_USER storage is live.
        if unsafe { ConvertSidToStringSidW(sid, &mut text) } == 0 {
            return Err(io::Error::last_os_error());
        }
        let mut len = 0;
        // SAFETY: returned SID string is NUL terminated.
        while unsafe { *text.add(len) } != 0 {
            len += 1;
        }
        let result = unsafe { String::from_utf16_lossy(std::slice::from_raw_parts(text, len)) };
        unsafe {
            LocalFree(text.cast());
        }
        Ok(result)
    })();
    unsafe {
        CloseHandle(token);
    }
    result
}

fn wide_path(path: &Path) -> Vec<u16> {
    path.as_os_str().encode_wide().chain([0]).collect()
}
