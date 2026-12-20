//! Explicit native CUDA placement organized 1:1 with `cuda/kernels/` domains.

pub(crate) mod attention;
pub(crate) mod cohort;
pub(crate) mod device;
mod elementwise;
pub(crate) mod kv;
pub(crate) mod kv_cache;
pub(crate) mod kv_disk;
pub(crate) mod moe;
mod projection;
mod recurrent;
mod sampling;
pub(crate) mod workspace;

use std::sync::{Arc, Mutex};

use device::{
    accounting::Credit,
    buffer::Buffer,
    context::Context,
    weights::{MatrixStorage, WeightBatch},
};

use crate::{
    CudaCompute, DeviceMemory, Result,
    ops::WeightType,
    ops::{DeltaNet, DeviceBackend},
};

pub(crate) struct Cuda {
    context: Arc<Context>,
    packing: Mutex<Option<Packing>>,
    decode_packing: Option<BalancedPacking>,
    bf16_split_scratch: Option<Buffer>,
    wy_scratch: Mutex<Option<WyScratch>>,
    compute: CudaCompute,
    pending_weights: Mutex<Option<Box<WeightBatch>>>,
    #[cfg(test)]
    warp_routes: std::sync::atomic::AtomicBool,
}

impl Cuda {
    pub(crate) fn open(ordinal: u32, compute: CudaCompute) -> Result<Self> {
        let context = Context::open(ordinal, compute == CudaCompute::Balanced)?;
        let (decode_packing, bf16_split_scratch) = if compute == CudaCompute::Balanced {
            let _guard = context.enter()?;
            let capacity = 524_288usize;
            let groups = capacity / 32;
            let pack = BalancedPacking {
                capacity,
                digits: Buffer::new(&context, capacity, false)?,
                scales: Buffer::new(&context, groups * 4, false)?,
                sums: Buffer::new(&context, groups * 4, false)?,
            };
            // 4 * 16 * 4096 f32 = 1 MiB fixed deterministic split-K scratch (CUDA-Graph safe).
            let split = Buffer::new(&context, 262_144 * 4, false)?;
            (Some(pack), Some(split))
        } else {
            (None, None)
        };
        Ok(Self {
            context,
            packing: Mutex::new(None),
            decode_packing,
            bf16_split_scratch,
            wy_scratch: Mutex::new(None),
            compute,
            pending_weights: Mutex::new(None),
            #[cfg(test)]
            warp_routes: std::sync::atomic::AtomicBool::new(false),
        })
    }

    pub(crate) fn is_balanced(&self) -> bool {
        self.compute == CudaCompute::Balanced
    }

    pub(crate) fn decode_packing_fits(&self, capacity: usize) -> bool {
        self.decode_packing
            .as_ref()
            .is_some_and(|p| p.capacity >= capacity)
    }

    pub(crate) fn configure_allocation_limits(
        &self,
        resident_vram_bytes: Option<usize>,
        vram_budget_bytes: Option<usize>,
    ) -> Result<()> {
        self.context
            .configure_allocation_limits(resident_vram_bytes, vram_budget_bytes)
    }

    pub(crate) fn reserve(&self, bytes: usize) -> Result<Credit> {
        self.context.reserve(bytes)
    }

    pub(crate) fn remaining_budget(&self) -> Option<usize> {
        self.context.remaining_budget()
    }

    #[cfg(test)]
    pub(crate) fn context_observer(&self) -> ContextObserver {
        ContextObserver(Arc::downgrade(&self.context))
    }

    #[cfg(test)]
    pub(crate) fn reserved_bytes(&self) -> usize {
        self.context.reserved_bytes()
    }

    #[cfg(test)]
    pub(crate) fn peak_charged_bytes(&self) -> usize {
        self.context.peak_charged_bytes()
    }

    #[cfg(test)]
    pub(crate) fn allocate_words_with_credit(
        &self,
        words: usize,
        zero: bool,
        credit: Credit,
    ) -> Result<Buffer> {
        let bytes = words
            .checked_mul(4)
            .ok_or_else(|| crate::Error::invalid("CUDA allocation size overflow"))?;
        Buffer::new_with_credit(&self.context, bytes, zero, credit)
    }

    pub(crate) fn try_allocate_bytes_with_credit(
        &self,
        bytes: usize,
        zero: bool,
        credit: Credit,
    ) -> std::result::Result<Buffer, (crate::Error, Option<Credit>)> {
        Buffer::try_new_with_credit(&self.context, bytes, zero, credit)
    }

    pub(crate) fn try_normalized_input_with_credit(
        &self,
        width: usize,
        count: usize,
        credit: Credit,
    ) -> std::result::Result<Buffer, (crate::Error, Option<Credit>)> {
        let Some(bytes) = width.checked_mul(count).and_then(|w| w.checked_mul(4)) else {
            return Err((
                crate::Error::invalid("CUDA allocation size overflow"),
                Some(credit),
            ));
        };
        Buffer::try_new_with_credit(&self.context, bytes, false, credit)
            .map(|b| b.for_balanced_norm(self.compute == crate::CudaCompute::Balanced))
    }

    pub(crate) fn build_logits(
        vocab: usize,
        values: Buffer,
        partials: Buffer,
        selected: Buffer,
        sample_buf: Buffer,
        sample_out: Buffer,
    ) -> Logits {
        Logits {
            values,
            partials,
            selected,
            sample_buf,
            sample_out,
            blocks: vocab.div_ceil(1024).clamp(1, 256),
        }
    }

    pub(crate) fn memory(&self) -> Result<DeviceMemory> {
        self.context.memory()
    }

    pub(crate) fn synchronize(&self) -> Result<()> {
        self.context.synchronize()
    }

    pub(crate) fn schedule_ready(schedule: &Option<device::graph::Graph>) -> bool {
        schedule
            .as_ref()
            .is_some_and(device::graph::Graph::is_ready)
    }

    pub(crate) fn capture_schedule(
        &self,
        schedule: &mut Option<device::graph::Graph>,
        operation: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        if schedule.is_none() {
            *schedule = Some(device::graph::Graph::new(&self.context)?);
        }
        let graph = schedule.as_mut().expect("CUDA schedule");
        graph.capture(|stream| self.context.on_stream(stream, operation))
    }

    pub(crate) fn launch_schedule(&self, schedule: &Option<device::graph::Graph>) -> Result<()> {
        let graph = schedule
            .as_ref()
            .ok_or_else(|| crate::Error::invalid("CUDA schedule has not been captured"))?;
        graph.launch_default()
    }

    /// Loads or probes the cached `MachineProfile` for this CUDA device and cache dir.
    pub(crate) fn machine_profile(&self) -> crate::runtime::placement::machine::MachineProfile {
        self.profile_at(&crate::runtime::placement::machine::default_cache_dir())
    }

    pub(crate) fn profile_at(
        &self,
        dir: &std::path::Path,
    ) -> crate::runtime::placement::machine::MachineProfile {
        use crate::runtime::placement::machine::{GpuProbeSpec, MachineProfile};
        let vram_total_mib = self.memory().map_or(0, |m| (m.total >> 20) as u64);
        MachineProfile::load_or_probe(
            dir,
            Some(GpuProbeSpec {
                gpu_name: self.context.device_name(),
                vram_total_mib,
                probe: &|| self.context.probe_bandwidths(),
            }),
        )
    }

    /// Launches batched greedy argmax over `[count, vocab]` logits (CUDA-Graph safe).
    pub(crate) fn launch_batched_greedy(
        &self,
        batch_logits: &Buffer,
        vocab: usize,
        count: usize,
        partials: &mut Buffer,
        selected_buf: &mut Buffer,
    ) -> Result<()> {
        use device::dispatch::{dim, launch};
        let blocks = vocab.div_ceil(256).clamp(1, 256);
        launch!(self, CohortSelectPartial, [dim(count * blocks), 1, 1], 256;
            batch_logits.pointer(), dim(vocab), dim(blocks), partials.pointer())?;
        launch!(self, CohortSelectFinal, [dim(count), 1, 1], 256;
            partials.pointer(), dim(blocks), selected_buf.pointer())
    }

    /// Reads the `count` argmax IDs produced by `launch_batched_greedy`.
    pub(crate) fn read_batched_greedy(
        &self,
        selected_buf: &Buffer,
        vocab: usize,
        count: usize,
    ) -> Result<Vec<Option<u32>>> {
        let mut raw = vec![0u32; count * 2];
        selected_buf.download_ids(&mut raw)?;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let id = raw[2 * i];
            let invalid = raw[2 * i + 1];
            if invalid != 0 || (id as usize) >= vocab {
                return Err(crate::Error::device(
                    "non-finite logit in batched greedy decode",
                ));
            }
            out.push(Some(id));
        }
        Ok(out)
    }

    /// Selects or samples one row from a batched `[batch, vocab]` logits buffer
    /// into `scratch`, reusing the exact GPU greedy/nucleus kernels.
    pub(crate) fn finish_batched_logits_row(
        &self,
        batch_logits: &Buffer,
        row_index: usize,
        vocab: usize,
        scratch: &mut Logits,
        host: &mut [f32],
        mode: crate::DecodeMode,
    ) -> Result<Option<u32>> {
        let row_bytes = vocab * 4;
        scratch
            .values
            .copy_range_from(0, batch_logits, row_index * row_bytes, row_bytes)?;
        self.select_logits(scratch)?;
        match mode {
            crate::DecodeMode::Greedy => self.select_greedy_device(scratch, host),
            crate::DecodeMode::Sampled(options, draw) => {
                if let Some(id) = self.sample_logits_device(scratch, options, draw)? {
                    Ok(Some(id))
                } else {
                    scratch.values.download_f32(host)?;
                    Ok(None)
                }
            }
            crate::DecodeMode::Logits => {
                scratch.values.download_f32(host)?;
                Ok(None)
            }
        }
    }

    fn select_greedy_device(&self, scratch: &Logits, host: &mut [f32]) -> Result<Option<u32>> {
        use crate::ops::Ops;
        self.read_greedy(scratch, host)
    }
}

enum Packing {
    Strict(ActivationPacking),
    Balanced(BalancedPacking),
}

pub(crate) struct BalancedPacking {
    capacity: usize,
    digits: Buffer,
    scales: Buffer,
    sums: Buffer,
}

struct WyScratch {
    chunks_heads: usize,
    w_buf: Buffer,
    u_buf: Buffer,
    p_buf: Buffer,
    g_buf: Buffer,
}

struct ActivationPacking {
    capacity: usize,
    digits: Buffer,
    scales: Buffer,
    residuals: Buffer,
    flags: Buffer,
}

#[derive(Clone)]
pub(crate) struct Matrix {
    data: MatrixStorage,
    q4_panels: bool,
    q6_panels: bool,
    kind: WeightType,
    columns: usize,
    rows: usize,
}

impl Matrix {
    fn scale_pointer(&self) -> u64 {
        self.data.pointer() + (self.rows.next_multiple_of(16) * self.columns) as u64
    }
}

pub(crate) struct Conv {
    history: Buffer,
    taps: usize,
}

impl Conv {
    pub(crate) fn history_buf(&self) -> &Buffer {
        &self.history
    }
}

pub(crate) struct Kv {
    keys: Buffer,
    values: Buffer,
    context: usize,
    capacity: usize,
    f16: bool,
}

impl Kv {
    pub(crate) fn keys_buf(&self) -> &Buffer {
        &self.keys
    }

    pub(crate) fn values_buf(&self) -> &Buffer {
        &self.values
    }

    pub(crate) fn row_bytes(&self) -> usize {
        self.keys.bytes() / self.capacity
    }

    pub(crate) fn is_full(&self) -> bool {
        self.capacity == self.context
    }

    pub(crate) fn is_f16(&self) -> bool {
        self.f16
    }
}

pub(crate) struct Logits {
    values: Buffer,
    partials: Buffer,
    selected: Buffer,
    sample_buf: Buffer,
    sample_out: Buffer,
    blocks: usize,
}

impl Logits {
    #[cfg(test)]
    pub(crate) fn download_selected_for_test(&self) -> Result<[u32; 3]> {
        let mut sel = [0u32; 3];
        self.selected.download_ids(&mut sel)?;
        Ok(sel)
    }

    pub(crate) fn into_credit(self) -> Option<Credit> {
        let mut total = self.values.into_credit()?;
        total.merge(self.partials.into_credit()?).ok()?;
        total.merge(self.selected.into_credit()?).ok()?;
        total.merge(self.sample_buf.into_credit()?).ok()?;
        total.merge(self.sample_out.into_credit()?).ok()?;
        Some(total)
    }
}

#[cfg(test)]
mod tests;

impl DeviceBackend for Cuda {
    type DeltaState = recurrent::CudaDeltaState;

    fn delta_state(
        &self,
        conv_dim: usize,
        conv_kernel: usize,
        num_v_heads: usize,
        key_head_dim: usize,
        value_head_dim: usize,
    ) -> Result<Self::DeltaState> {
        self.allocate_delta_state(
            conv_dim,
            conv_kernel,
            num_v_heads,
            key_head_dim,
            value_head_dim,
            !self.is_balanced(),
        )
    }

    fn delta_state_f32(
        &self,
        conv_dim: usize,
        conv_kernel: usize,
        num_v_heads: usize,
        key_head_dim: usize,
        value_head_dim: usize,
    ) -> Result<Self::DeltaState> {
        self.allocate_delta_state(
            conv_dim,
            conv_kernel,
            num_v_heads,
            key_head_dim,
            value_head_dim,
            true,
        )
    }

    fn reset_delta_state(&self, state: &mut Self::DeltaState) -> Result<()> {
        state.reset()
    }

    fn add_residual(&self, dst: &mut Buffer, branch: &Buffer, len: usize) -> Result<()> {
        self.add_residual_inplace(dst, branch, len)
    }

    fn add_residual_norm(
        &self,
        hidden: &mut Buffer,
        branch: &Buffer,
        weight: &Buffer,
        epsilon: f32,
        shape: (usize, usize),
        normed: &mut Buffer,
    ) -> Result<()> {
        self.add_residual_and_norm(hidden, branch, weight, epsilon, shape, normed)
    }

    fn deltanet(&self, state: &mut Self::DeltaState, args: DeltaNet<'_, Self>) -> Result<()> {
        self.run_deltanet(state, args)
    }
}

#[cfg(test)]
pub(crate) struct ContextObserver(std::sync::Weak<Context>);

#[cfg(test)]
impl ContextObserver {
    pub(crate) fn is_alive(&self) -> bool {
        self.0.upgrade().is_some()
    }

    pub(crate) fn strong_count(&self) -> usize {
        self.0.strong_count()
    }
}
