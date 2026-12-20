//! Context lifetime, kernel dispatch and allocation accounting.

#[cfg(test)]
mod abi;
mod kernels;

use kernels::KERNEL_NAMES;
pub(in crate::cuda) use kernels::Kernel;

use std::{cell::Cell, ffi::c_void, sync::Arc};

use super::{
    accounting::{AllocationAccounting, Credit},
    driver::Driver,
};
use crate::{Error, Result};

const PROGRAM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kernels.ptx"));
const PROGRAM_FAST: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kernels_fast.ptx"));

thread_local! {
    // Only the capture closure changes this. Each host thread restores its
    // previous stream, and unrelated contexts keep their default stream.
    static LAUNCH_STREAM: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
}

struct StreamScope((usize, usize));

impl Drop for StreamScope {
    fn drop(&mut self) {
        LAUNCH_STREAM.set(self.0);
    }
}

pub(in crate::cuda) struct Context {
    pub(in crate::cuda) api: Driver,
    // Opaque CUDA handles. The driver permits use by multiple host threads
    // after making the context current on that thread.
    raw: usize,
    device_name: String,
    functions: Vec<usize>,
    accounting: Arc<AllocationAccounting>,
    #[cfg(feature = "cuda-timing")]
    profile: std::sync::Mutex<super::profiling::Profile>,
}

impl Context {
    pub(in crate::cuda) fn open(ordinal: u32, fast_ptx: bool) -> Result<Arc<Self>> {
        let api = Driver::load()?;
        let ordinal = i32::try_from(ordinal).map_err(|_| Error::invalid("CUDA device index"))?;
        let mut device = 0;
        let mut major = 0;
        let mut minor = 0;
        let mut version = 0;
        let mut raw = std::ptr::null_mut();
        // SAFETY: scalar outputs have the CUDA Driver ABI types. No handles
        // are used before the corresponding call succeeds.
        unsafe {
            api.check((api.init)(0), "initialize CUDA")?;
            api.check((api.get_device)(&mut device, ordinal), "select CUDA device")?;
            let mut name_buf = [0_i8; 256];
            api.check(
                (api.device_name)(name_buf.as_mut_ptr().cast(), name_buf.len() as i32, device),
                "query CUDA device name",
            )?;
            let name_cstr = std::ffi::CStr::from_ptr(name_buf.as_ptr().cast());
            let device_name = name_cstr.to_string_lossy().into_owned();
            api.check(
                (api.attribute)(&mut major, 75, device),
                "CUDA capability major",
            )?;
            api.check(
                (api.attribute)(&mut minor, 76, device),
                "CUDA capability minor",
            )?;
            api.check((api.driver_version)(&mut version), "CUDA driver version")?;
            if (major, minor) != (12, 0) || version < 12080 {
                return Err(Error::unsupported(format!(
                    "CUDA requires compute capability 12.0 and driver API >= 12.8, found {major}.{minor}, {version}"
                )));
            }
            api.check((api.create)(&mut raw, 0, device), "create CUDA context")?;
            let mut context = Self {
                api,
                raw: raw as usize,
                device_name,
                functions: Vec::with_capacity(KERNEL_NAMES.len()),
                accounting: AllocationAccounting::new(),
                #[cfg(feature = "cuda-timing")]
                profile: Default::default(),
            };
            #[cfg(feature = "cuda-timing")]
            context.report_context("before_program")?;
            context.load_program(if fast_ptx { PROGRAM_FAST } else { PROGRAM })?;
            #[cfg(feature = "cuda-timing")]
            context.report_context("after_program")?;
            context.pop()?;
            Ok(Arc::new(context))
        }
    }

    pub(in crate::cuda) fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Probes VRAM D2D and pinned PCIe H2D/D2H bandwidths (GB/s) with small temporary buffers.
    pub(in crate::cuda) fn probe_bandwidths(&self) -> Result<(f64, f64, f64)> {
        const D2D_BYTES: usize = 32 << 20;
        const PCIE_BYTES: usize = 16 << 20;
        const REPS: usize = 6;
        let _guard = self.enter()?;
        let (mut d_a, mut d_b) = (0_u64, 0_u64);
        let mut h_pin: *mut c_void = std::ptr::null_mut();
        // SAFETY: current context is active; all allocations are freed before returning.
        unsafe {
            self.api
                .check((self.api.alloc)(&mut d_a, D2D_BYTES), "probe alloc A")?;
            if let Err(err) = self
                .api
                .check((self.api.alloc)(&mut d_b, D2D_BYTES), "probe alloc B")
            {
                (self.api.free)(d_a);
                return Err(err);
            }
            if let Err(err) = self.api.check(
                (self.api.host_alloc)(&mut h_pin, PCIE_BYTES, 0),
                "probe pin",
            ) {
                (self.api.free)(d_b);
                (self.api.free)(d_a);
                return Err(err);
            }
        }
        let measure = |op: &dyn Fn() -> Result<()>| -> Result<f64> {
            op()?;
            self.synchronize()?;
            let t0 = std::time::Instant::now();
            for _ in 0..REPS {
                op()?;
            }
            self.synchronize()?;
            Ok(t0.elapsed().as_secs_f64().max(1e-6))
        };
        let d2d_s = measure(&|| {
            // SAFETY: live device buffers of `D2D_BYTES`.
            self.api.check(
                unsafe { (self.api.copy_dto_d_async)(d_b, d_a, D2D_BYTES, std::ptr::null_mut()) },
                "probe D2D",
            )
        });
        let h2d_s = measure(&|| {
            // SAFETY: live device and pinned host buffers of `PCIE_BYTES`.
            self.api.check(
                unsafe { (self.api.upload_async)(d_a, h_pin, PCIE_BYTES, std::ptr::null_mut()) },
                "probe H2D",
            )
        });
        let d2h_s = measure(&|| {
            // SAFETY: live device and pinned host buffers of `PCIE_BYTES`.
            self.api.check(
                unsafe { (self.api.download_async)(h_pin, d_a, PCIE_BYTES, std::ptr::null_mut()) },
                "probe D2H",
            )
        });
        // SAFETY: freeing owned allocations from this context.
        unsafe {
            (self.api.host_free)(h_pin);
            (self.api.free)(d_b);
            (self.api.free)(d_a);
        }
        let to_gbs = |bytes: usize, secs: f64| (bytes * REPS) as f64 / (secs * 1e9);
        Ok((
            to_gbs(D2D_BYTES * 2, d2d_s?),
            to_gbs(PCIE_BYTES, h2d_s?),
            to_gbs(PCIE_BYTES, d2h_s?),
        ))
    }

    fn load_program(&mut self, program: &[u8]) -> Result<()> {
        let mut module = std::ptr::null_mut();
        // SAFETY: the newly created context is current; `program` is a
        // NUL-terminated PTX image embedded by the build script.
        unsafe {
            self.api.check(
                (self.api.module_load)(&mut module, program.as_ptr().cast()),
                "load native CUDA kernels",
            )?;
            for name in KERNEL_NAMES {
                let mut handle = std::ptr::null_mut();
                self.api.check(
                    (self.api.function)(&mut handle, module, name.as_ptr()),
                    &format!("load CUDA kernel {}", name.to_string_lossy()),
                )?;
                self.functions.push(handle as usize);
                // Prefer maximum shared memory carveout (100 KiB on Ada/Ampere)
                // for high-SMEM FlashAttention kernels so 2 CTAs fit per SM.
                if *name == c"paged_attn_prefill_q8_gqa4_d256"
                    || *name == c"paged_attn_prefill_q4_gqa4_d256"
                    || *name == c"paged_attn_prefill_f16_gqa6_d128"
                    || *name == c"paged_attn_prefill_q8_gqa6_d128"
                    || *name == c"paged_attn_prefill_q4_gqa6_d128"
                    || *name == c"paged_attn_prefill_f16_gqa3_d128"
                    || *name == c"paged_attn_prefill_q8_gqa3_d128"
                    || *name == c"paged_attn_prefill_q4_gqa3_d128"
                {
                    let _ = (self.api.function_set_attribute)(handle, 9, 100);
                }
                #[cfg(feature = "cuda-timing")]
                self.report_kernel(handle, name)?;
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda-timing")]
    fn report_kernel(&self, handle: *mut c_void, name: &std::ffi::CStr) -> Result<()> {
        // CUDA function attributes: maximum threads, static shared memory,
        // local memory per thread, and hardware-allocated registers.
        let mut values = [0; 4];
        for (value, attribute) in values.iter_mut().zip([0, 1, 3, 4]) {
            // SAFETY: module function belongs to the current context.
            self.api.check(
                unsafe { (self.api.function_attribute)(value, attribute, handle) },
                "query CUDA kernel resources",
            )?;
        }
        eprintln!(
            "cuda_kernel name={} max_threads={} shared_bytes={} local_bytes={} registers={}",
            name.to_string_lossy(),
            values[0],
            values[1],
            values[2],
            values[3]
        );
        Ok(())
    }

    #[cfg(feature = "cuda-timing")]
    fn report_context(&self, phase: &str) -> Result<()> {
        let (mut free, mut total, mut stack) = (0, 0, 0);
        // SAFETY: the context is current; outputs are live size_t values.
        unsafe {
            self.api.check(
                (self.api.memory_info)(&mut free, &mut total),
                "query CUDA memory",
            )?;
            self.api.check(
                (self.api.context_limit)(&mut stack, 0),
                "query CUDA stack limit",
            )?;
        }
        eprintln!("cuda_context phase={phase} free={free} total={total} stack={stack}");
        Ok(())
    }

    pub(in crate::cuda) fn enter(&self) -> Result<Current<'_>> {
        // SAFETY: context is live through the returned guard.
        self.api.check(
            unsafe { (self.api.push)(self.raw as *mut c_void) },
            "enter CUDA context",
        )?;
        Ok(Current(self, std::marker::PhantomData))
    }

    fn pop(&self) -> Result<()> {
        let mut popped = std::ptr::null_mut();
        // SAFETY: every pop balances creation or a successful push.
        self.api
            .check(unsafe { (self.api.pop)(&mut popped) }, "leave CUDA context")?;
        if popped as usize != self.raw {
            return Err(Error::device("unexpected CUDA context on thread"));
        }
        Ok(())
    }

    pub(in crate::cuda) fn synchronize(&self) -> Result<()> {
        // SAFETY: the context is current within the operation scope.
        self.api
            .check(unsafe { (self.api.synchronize)() }, "synchronize CUDA")
    }

    pub(in crate::cuda) fn on_stream(
        &self,
        stream: usize,
        operation: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        let _scope = StreamScope(LAUNCH_STREAM.replace((self.raw, stream)));
        operation()
    }

    pub(super) fn stream(&self) -> *mut c_void {
        let (context, stream) = LAUNCH_STREAM.get();
        if context == self.raw {
            stream as *mut c_void
        } else {
            std::ptr::null_mut()
        }
    }

    pub(in crate::cuda) unsafe fn launch<const N: usize>(
        &self,
        kernel: Kernel,
        grid: [u32; 3],
        block: [u32; 3],
        mut args: [*mut c_void; N],
    ) -> Result<()> {
        #[cfg(test)]
        abi::check(kernel, N)?;
        #[cfg(feature = "cuda-timing")]
        let (profile, started) = {
            let mut profile = self.profile.lock().expect("CUDA timing lock");
            let started = profile.begin(&self.api)?;
            (profile, started)
        };
        // SAFETY: callers supply matching scalar parameter layouts and
        // bounds-checked device buffers from this context. CUDA copies the
        // parameter values before returning. The legacy default stream
        // orders launches and copies; buffers outlive queued work.
        let status = unsafe {
            (self.api.launch)(
                self.functions[kernel as usize] as *mut c_void,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                0,
                self.stream(),
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        let name = KERNEL_NAMES[kernel as usize].to_str().unwrap();
        self.api.check(status, name)?;
        #[cfg(feature = "cuda-timing")]
        profile.finish(&self.api, name, started)?;
        Ok(())
    }

    pub(in crate::cuda) fn configure_allocation_limits(
        &self,
        resident_vram_bytes: Option<usize>,
        vram_budget_bytes: Option<usize>,
    ) -> Result<()> {
        self.accounting
            .configure_limits(resident_vram_bytes, vram_budget_bytes)
    }

    pub(in crate::cuda) fn accounting(&self) -> &Arc<AllocationAccounting> {
        &self.accounting
    }

    pub(in crate::cuda) fn reserve(&self, bytes: usize) -> Result<Credit> {
        self.accounting.reserve(bytes)
    }

    pub(in crate::cuda) fn reclaim_allocated_to_credit(&self, bytes: usize) -> Credit {
        self.accounting.reclaim_to_credit(bytes)
    }

    pub(in crate::cuda) fn remaining_budget(&self) -> Option<usize> {
        self.accounting.remaining_budget()
    }

    #[cfg(test)]
    pub(in crate::cuda) fn reserved_bytes(&self) -> usize {
        self.accounting.snapshot().reserved
    }

    #[cfg(test)]
    pub(in crate::cuda) fn peak_charged_bytes(&self) -> usize {
        self.accounting.snapshot().peak_charged
    }

    pub(in crate::cuda) fn account_free(&self, bytes: usize) {
        self.accounting.account_free(bytes);
    }

    pub(in crate::cuda) fn memory(&self) -> Result<crate::DeviceMemory> {
        let _guard = self.enter()?;
        let mut free = 0;
        let mut total = 0;
        // SAFETY: current context and valid size_t outputs.
        self.api.check(
            unsafe { (self.api.memory_info)(&mut free, &mut total) },
            "CUDA memory info",
        )?;
        let snap = self.accounting.snapshot();
        Ok(crate::DeviceMemory {
            allocated: snap.allocated,
            peak_allocated: snap.peak_allocated,
            free,
            total,
        })
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: all owned buffers retain the context, and have dropped
        // before this last reference. Destroy also releases its loaded module.
        unsafe { (self.api.destroy)(self.raw as *mut c_void) };
    }
}

/// A current-context scope belongs to the invoking host thread.
pub(crate) struct Current<'a>(&'a Context, std::marker::PhantomData<std::rc::Rc<()>>);

impl Drop for Current<'_> {
    fn drop(&mut self) {
        let _ = self.0.pop();
    }
}
