//! Context lifetime, kernel dispatch and allocation accounting.

#[cfg(test)]
mod abi;

use std::{
    cell::Cell,
    ffi::{CStr, c_void},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use super::driver::Driver;
use crate::{Error, Result};

const PROGRAM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kernels.ptx"));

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

macro_rules! kernels {
    ($($(#[$meta:meta])* $variant:ident: $name:literal),+ $(,)?) => {
        #[derive(Clone, Copy)]
        #[repr(usize)]
        pub(super) enum Kernel { $($(#[$meta])* $variant),+ }
        const KERNEL_NAMES: &[&CStr] = &[
            $($(#[$meta])* $name),+
        ];
    };
}

kernels! {
    PackQ8: c"pack_q8",
    Embed: c"embed",
    ProjectQ8: c"project_q8",
    ProjectQ8Group4: c"project_q8_group4",
    CohortProjectQ8Four: c"cohort_project_q8_four",
    CohortProjectQ8Eight: c"cohort_project_q8_eight",
    CohortProjectQ8GroupFour: c"cohort_project_q8_group4_four",
    CohortProjectQ8GroupEight: c"cohort_project_q8_group4_eight",
    CohortSwiGluQ8Four: c"cohort_swiglu_q8_four",
    CohortSwiGluQ8Eight: c"cohort_swiglu_q8_eight",
    ProjectSwiGluQ8: c"project_swiglu_q8",
    ProjectF32: c"project_f32",
    #[cfg(test)]
    ProjectF32Serial: c"project_f32_serial",
    #[cfg(test)]
    ProjectF32OrderedWarp: c"project_f32_ordered_warp",
    #[cfg(test)]
    ProjectQ8Scalar: c"project_q8_scalar",
    ProjectEncoded: c"project_encoded",
    #[cfg(test)]
    ProjectEncodedGenericProbe: c"project_encoded_generic_probe",
    #[cfg(test)]
    PositiveSumProbe: c"positive_sum_probe",
    #[cfg(test)]
    Q4BlockSums: c"q4_block_sums",
    #[cfg(test)]
    Q4MmaPrefill: c"q4_mma_prefill",
    #[cfg(test)]
    PackQ4Tiles: c"pack_q4_tiles",
    #[cfg(test)]
    Q4TileMmaPrefill: c"q4_tile_mma_prefill",
    #[cfg(test)]
    ProjectEncodedBlockOrdered: c"project_encoded_block_ordered",
    #[cfg(test)]
    ProjectEncodedSerial: c"project_encoded_serial",
    #[cfg(test)]
    ProjectEncodedRowSerial: c"project_encoded_row_serial",
    #[cfg(test)]
    ProjectEncodedOrderedWarp: c"project_encoded_ordered_warp",
    #[cfg(test)]
    ProjectOrderedRows4: c"project_ordered_rows4",
    #[cfg(test)]
    RoutedProjectOrderedRows4: c"routed_project_ordered_rows4",
    MellumPrepare: c"mellum_prepare",
    MellumRoutes: c"mellum_routes",
    #[cfg(test)]
    MellumRoutesWarp: c"mellum_routes_warp",
    #[cfg(test)]
    PortableExpProbe: c"portable_exp_probe",
    #[cfg(test)]
    PortableExpCertifiedProbe: c"portable_exp_certified_probe",
    #[cfg(test)]
    OrderedSignedProbe: c"ordered_signed_probe",
    RoutedProject: c"routed_project",
    RoutedGroupPlan: c"plan_routed_groups",
    #[cfg(test)]
    RoutedOctetPlan: c"plan_routed_octets",
    RoutedParallelGroupPlan: c"plan_routed_parallel_groups",
    #[cfg(test)]
    RoutedParallelOctetPlan: c"plan_routed_parallel_octets",
    #[cfg(test)]
    RoutedInvalidateRows: c"invalidate_routed_rows",
    #[cfg(test)]
    Q4RoutedMma: c"q4_routed_mma",
    #[cfg(test)]
    RoutedProjectGrouped: c"routed_project_grouped",
    RoutedProjectReuse: c"routed_project_reuse",
    #[cfg(test)]
    RoutedDownMma: c"routed_down_mma",
    #[cfg(test)]
    RoutedProjectSerial: c"routed_project_serial",
    #[cfg(test)]
    RoutedProjectRowSerial: c"routed_project_row_serial",
    #[cfg(test)]
    RoutedProjectOrderedWarp: c"routed_project_ordered_warp",
    RoutedReduce: c"routed_reduce",
    MellumAccumulate: c"mellum_accumulate",
    MellumConcat: c"mellum_concat",
    BatchQ8: c"batch_q8",
    PackActivations: c"pack_activations",
    BatchQ8Int8: c"batch_q8_int8",
    BatchQ8Int8Full: c"batch_q8_int8_full",
    BatchQ8Int8Wide: c"batch_q8_int8_wide",
    BatchQ8Int8WideSplit: c"batch_q8_int8_wide_split",
    BatchQ8Int8SwiGlu: c"batch_q8_int8_swiglu",
    BatchQ8Int8SplitK: c"batch_q8_int8_split_k",
    BatchQ8Int8SwiGluSplitK: c"batch_q8_int8_swiglu_split_k",
    PackQuantized: c"pack_quantized_activations",
    PackQuantizedTokens: c"pack_quantized_tokens",
    BatchQuantized: c"batch_q8_quantized",
    BatchQuantizedFull: c"batch_q8_quantized_full",
    BatchQuantizedTiled16: c"batch_q8_quantized_tiled16",
    BatchQuantizedTiled32: c"batch_q8_quantized_tiled",
    BatchQuantizedSplitK: c"batch_q8_quantized_split_k",
    BatchQuantizedSwiGlu: c"batch_q8_quantized_swiglu",
    BatchQuantizedSwiGluFull: c"batch_q8_quantized_swiglu_full",
    BatchQuantizedSwiGluTiled: c"batch_q8_quantized_swiglu_tiled",
    BatchQuantizedSwiGluSplitK: c"batch_q8_quantized_swiglu_split_k",
    CohortQuantizedSplitK: c"cohort_q8_quantized_split_k",
    CohortQuantizedGroup4SplitK: c"cohort_q8_quantized_group4_split_k",
    CohortQuantizedSwiGluSplitK: c"cohort_q8_quantized_swiglu_split_k",
    ProjectQuantized: c"project_q8_quantized",
    ProjectQuantizedGatePartition: c"project_swiglu_q8_quantized_gate_partition",
    ProjectQuantizedGroup4: c"project_q8_quantized_group4",
    ProjectQuantizedSwiGlu: c"project_swiglu_q8_quantized",
    ProjectQuantizedSwiGluEncoded: c"project_swiglu_q8_quantized_encoded",
    BatchF32: c"batch_f32",
    Norm: c"norm",
    NormQ16: c"norm_q16",
    NormQ16Batch: c"norm_q16_batch",
    Residual: c"residual",
    ResidualNorm: c"residual_norm",
    ResidualNormQ16: c"residual_norm_q16",
    ResidualNormQ16Batch: c"residual_norm_q16_batch",
    SwiGlu: c"swiglu",
    Rotations: c"rotations",
    #[cfg(test)]
    RotationsTable: c"rotations_table",
    ShortConv: c"short_conv",
    ShortConvBatch: c"short_conv_batch",
    ShortConvCommit: c"short_conv_commit",
    PrepareAttention: c"prepare_attention",
    Attention: c"attention",
    AttentionLong: c"attention_long",
    AttentionBatch128: c"attention_batch_width128",
    AttentionPair128: c"attention_pair_width128",
    #[cfg(test)]
    StrictScores: c"strict_attention_scores",
    #[cfg(test)]
    StrictScoresFast: c"strict_attention_scores_fast",
    #[cfg(test)]
    StrictScoresShared: c"strict_attention_scores_shared",
    #[cfg(test)]
    StrictScoresShared4: c"strict_attention_scores_shared4",
    #[cfg(test)]
    StrictScoresKeyRows: c"strict_attention_scores_key_rows",
    #[cfg(test)]
    StrictSoftmax: c"strict_attention_softmax",
    #[cfg(test)]
    StrictSoftmaxParallelExp: c"strict_attention_softmax_parallel_exp",
    #[cfg(test)]
    StrictSoftmaxCertified: c"strict_attention_softmax_certified",
    #[cfg(test)]
    StrictValues: c"strict_attention_values",
    #[cfg(test)]
    StrictValuesShared: c"strict_attention_values_shared",
    #[cfg(test)]
    StrictValuesShared4: c"strict_attention_values_shared4",
    AttentionPartial: c"attention_partial",
    AttentionPartial128: c"attention_partial128",
    AttentionMerge: c"attention_merge",
    AttentionMergeLong: c"attention_merge_long",
    CommitAttention: c"commit_attention",
    SelectPartial: c"select_partial",
    SelectFinal: c"select_final",
    CohortRotations: c"cohort_rotations",
    #[cfg(test)]
    CohortRotationsTable: c"cohort_rotations_table",
    CohortConv: c"cohort_short_conv",
    CohortPrepareAttention: c"cohort_prepare_attention",
    CohortAttention: c"cohort_attention",
    CohortAttentionPartial: c"cohort_attention_partial",
    CohortAttentionPartial128: c"cohort_attention_partial128",
    CohortAttentionMerge: c"cohort_attention_merge",
    CohortSelectPartial: c"cohort_select_partial",
    CohortSelectFinal: c"cohort_select_final",
}

pub(super) struct Context {
    pub(super) api: Driver,
    // Opaque CUDA handles. The driver permits use by multiple host threads
    // after making the context current on that thread.
    raw: usize,
    functions: Vec<usize>,
    allocated: AtomicUsize,
    peak: AtomicUsize,
    #[cfg(feature = "cuda-timing")]
    profile: std::sync::Mutex<super::profiling::Profile>,
}

impl Context {
    pub(super) fn open(ordinal: u32) -> Result<Arc<Self>> {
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
        }
        let mut context = Self {
            api,
            raw: raw as usize,
            functions: Vec::with_capacity(KERNEL_NAMES.len()),
            allocated: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            #[cfg(feature = "cuda-timing")]
            profile: Default::default(),
        };
        #[cfg(feature = "cuda-timing")]
        context.report_context("before_program")?;
        context.load_program()?;
        #[cfg(feature = "cuda-timing")]
        context.report_context("after_program")?;
        context.pop()?;
        Ok(Arc::new(context))
    }

    fn load_program(&mut self) -> Result<()> {
        let mut module = std::ptr::null_mut();
        // SAFETY: the newly created context is current; PROGRAM is a
        // NUL-terminated PTX image embedded by the build script.
        unsafe {
            self.api.check(
                (self.api.module_load)(&mut module, PROGRAM.as_ptr().cast()),
                "load native CUDA kernels",
            )?;
            for name in KERNEL_NAMES {
                let mut handle = std::ptr::null_mut();
                self.api.check(
                    (self.api.function)(&mut handle, module, name.as_ptr()),
                    &format!("load CUDA kernel {}", name.to_string_lossy()),
                )?;
                self.functions.push(handle as usize);
                #[cfg(feature = "cuda-timing")]
                self.report_kernel(handle, name)?;
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda-timing")]
    fn report_kernel(&self, handle: *mut c_void, name: &CStr) -> Result<()> {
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

    pub(super) fn enter(&self) -> Result<Current<'_>> {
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

    pub(super) fn synchronize(&self) -> Result<()> {
        // SAFETY: the context is current within the operation scope.
        self.api
            .check(unsafe { (self.api.synchronize)() }, "synchronize CUDA")
    }

    pub(super) fn on_stream(
        &self,
        stream: usize,
        operation: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        let _scope = StreamScope(LAUNCH_STREAM.replace((self.raw, stream)));
        operation()
    }

    pub(super) fn capturing(&self) -> bool {
        !self.stream().is_null()
    }

    fn stream(&self) -> *mut c_void {
        let (context, stream) = LAUNCH_STREAM.get();
        if context == self.raw {
            stream as *mut c_void
        } else {
            std::ptr::null_mut()
        }
    }

    pub(super) unsafe fn launch<const N: usize>(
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

    pub(super) fn account_allocation(&self, bytes: usize) {
        let total = self.allocated.fetch_add(bytes, Ordering::Relaxed) + bytes;
        self.peak.fetch_max(total, Ordering::Relaxed);
    }

    pub(super) fn account_free(&self, bytes: usize) {
        self.allocated.fetch_sub(bytes, Ordering::Relaxed);
    }

    pub(super) fn memory(&self) -> Result<crate::DeviceMemory> {
        let _guard = self.enter()?;
        let mut free = 0;
        let mut total = 0;
        // SAFETY: current context and valid size_t outputs.
        self.api.check(
            unsafe { (self.api.memory_info)(&mut free, &mut total) },
            "CUDA memory info",
        )?;
        Ok(crate::DeviceMemory {
            allocated: self.allocated.load(Ordering::Relaxed),
            peak_allocated: self.peak.load(Ordering::Relaxed),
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
