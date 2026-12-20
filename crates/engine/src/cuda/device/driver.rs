//! Auditable CUDA Driver ABI. Device functions are loaded from the OS driver.

use std::ffi::{CStr, c_char, c_void};

use super::library::Library;
use crate::{Error, Result};

type Handle = *mut c_void;
type Status = i32;
type Pointer = u64;

macro_rules! driver_functions {
    ($($(#[$meta:meta])* $field:ident: $name:literal, ($($arg:ty),*) $(,)?;)*) => {
        pub(in crate::cuda) struct Driver {
            $(
                $(#[$meta])*
                pub(in crate::cuda) $field: unsafe extern "system" fn($($arg),*) -> Status,
            )*
            // Must outlive the function pointers.
            _library: Library,
        }

        impl Driver {
            pub(in crate::cuda) fn load() -> Result<Self> {
                let library = Library::open()?;
                Ok(Self {
                    $(
                        $(#[$meta])*
                        // SAFETY: each declared CUDA Driver API ABI matches
                        // its exact exported name, including version suffix.
                        $field: unsafe {
                            std::mem::transmute::<
                                *mut c_void, unsafe extern "system" fn($($arg),*) -> Status
                            >(library.symbol(CStr::from_bytes_with_nul(concat!($name, "\0").as_bytes())
                                .expect("terminated CUDA symbol"))?)
                        },
                    )*
                    _library: library,
                })
            }
        }
    };
}

driver_functions! {
    init: "cuInit", (u32);
    get_device: "cuDeviceGet", (*mut i32, i32);
    device_name: "cuDeviceGetName", (*mut c_char, i32, i32);
    attribute: "cuDeviceGetAttribute", (*mut i32, i32, i32);
    driver_version: "cuDriverGetVersion", (*mut i32);
    create: "cuCtxCreate_v2", (*mut Handle, u32, i32);
    destroy: "cuCtxDestroy_v2", (Handle);
    push: "cuCtxPushCurrent_v2", (Handle);
    pop: "cuCtxPopCurrent_v2", (*mut Handle);
    synchronize: "cuCtxSynchronize", ();
    stream_create: "cuStreamCreate", (*mut Handle, u32);
    stream_destroy: "cuStreamDestroy_v2", (Handle);
    stream_begin_capture: "cuStreamBeginCapture_v2", (Handle, i32);
    stream_end_capture: "cuStreamEndCapture", (Handle, *mut Handle);
    graph_instantiate: "cuGraphInstantiateWithFlags", (*mut Handle, Handle, u64);
    graph_launch: "cuGraphLaunch", (Handle, Handle);
    graph_destroy: "cuGraphDestroy", (Handle);
    graph_exec_destroy: "cuGraphExecDestroy", (Handle);
    module_load: "cuModuleLoadData", (*mut Handle, *const c_void);
    function: "cuModuleGetFunction", (*mut Handle, Handle, *const c_char);
    function_set_attribute: "cuFuncSetAttribute", (Handle, i32, i32);
    #[cfg(feature = "cuda-timing")]
    function_attribute: "cuFuncGetAttribute", (*mut i32, i32, Handle);
    #[cfg(feature = "cuda-timing")]
    context_limit: "cuCtxGetLimit", (*mut usize, i32);
    alloc: "cuMemAlloc_v2", (*mut Pointer, usize);
    free: "cuMemFree_v2", (Pointer);
    host_alloc: "cuMemHostAlloc", (*mut *mut c_void, usize, u32);
    host_free: "cuMemFreeHost", (*mut c_void);
    zero: "cuMemsetD8_v2", (Pointer, u8, usize);
    upload: "cuMemcpyHtoD_v2", (Pointer, *const c_void, usize);
    upload_async: "cuMemcpyHtoDAsync_v2", (Pointer, *const c_void, usize, Handle);
    download_async: "cuMemcpyDtoHAsync_v2", (*mut c_void, Pointer, usize, Handle);
    copy_dto_d_async: "cuMemcpyDtoDAsync_v2", (Pointer, Pointer, usize, Handle);
    stream_sync: "cuStreamSynchronize", (Handle);
    stream_wait_event: "cuStreamWaitEvent", (Handle, Handle, u32);
    download: "cuMemcpyDtoH_v2", (*mut c_void, Pointer, usize);
    memory_info: "cuMemGetInfo_v2", (*mut usize, *mut usize);
    launch: "cuLaunchKernel", (Handle, u32, u32, u32, u32, u32, u32, u32, Handle, *mut Handle, *mut Handle);
    error_name: "cuGetErrorName", (Status, *mut *const c_char);
    error_string: "cuGetErrorString", (Status, *mut *const c_char);
    event_create: "cuEventCreate", (*mut Handle, u32);
    event_destroy: "cuEventDestroy_v2", (Handle);
    event_record: "cuEventRecord", (Handle, Handle);
    event_wait: "cuEventSynchronize", (Handle);
    #[cfg(feature = "cuda-timing")]
    event_elapsed: "cuEventElapsedTime", (*mut f32, Handle, Handle);
}

impl Driver {
    pub(in crate::cuda) fn check(&self, status: Status, operation: &str) -> Result<()> {
        if status == 0 {
            return Ok(());
        }
        let mut name = std::ptr::null();
        let mut description = std::ptr::null();
        // SAFETY: valid output pointers; driver owns the returned static texts.
        unsafe {
            (self.error_name)(status, &mut name);
            (self.error_string)(status, &mut description);
        }
        let message = |p: *const c_char| {
            if p.is_null() {
                String::new()
            } else {
                // SAFETY: returned by the driver as a terminated static string.
                unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
            }
        };
        Err(Error::device(format!(
            "{operation}: {} ({status}) {}",
            message(name),
            message(description)
        )))
    }
}
