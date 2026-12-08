//! A contiguous CPU prefix and CUDA suffix. Only hidden activations cross
//! the device boundary. Weights and previously committed KV stay in place.

use super::{Config, Head, LAYERS, Loader, Stage, Workspace};
use super::{config::WIDTH, routing::RoutedOps};
use crate::{Error, Result, WorkspaceMemory, cpu::Cpu, cuda::Cuda, gguf::Gguf, ops::Ops};

#[cfg(test)]
mod pipeline;

pub(crate) struct Hybrid {
    cpu: Cpu,
    pub(super) gpu: Cuda,
    embedding: <Cpu as Ops>::Matrix,
    host_layers: Stage<Cpu>,
    pub(super) device_layers: Stage<Cuda>,
    pub(super) output: Head<Cuda>,
}

pub(crate) struct HybridWorkspace {
    host: Box<Workspace<Cpu>>,
    pub(super) device: Box<Workspace<Cuda>>,
}

fn resident_weight_bytes(gguf: &Gguf, split: usize) -> Result<u64> {
    gguf.tensor_sizes()
        .filter(|(name, _)| {
            name.starts_with("output")
                || name
                    .strip_prefix("blk.")
                    .and_then(|tail| tail.split_once('.'))
                    .and_then(|(i, _)| i.parse::<usize>().ok())
                    .is_some_and(|i| i >= split)
        })
        .try_fold(0_u64, |sum, (_, bytes)| sum.checked_add(bytes))
        .ok_or_else(|| Error::invalid("Mellum CUDA weight size overflow"))
}

impl Hybrid {
    pub(crate) fn load(
        mut gguf: Gguf,
        vocab: usize,
        cpu: Cpu,
        gpu: Cuda,
        gpu_layers: usize,
    ) -> Result<Self> {
        let config = Config::read(&gguf, vocab)?;
        if !matches!(config.file_type, 7 | 18) || !(1..LAYERS).contains(&gpu_layers) {
            return Err(Error::unsupported(
                "mixed Mellum placement requires Q8_0 or Q6_K and a nonempty layer range on each device",
            ));
        }
        let split = LAYERS - gpu_layers;
        let resident = resident_weight_bytes(&gguf, split)?;
        if resident > gpu.memory()?.free as u64 {
            return Err(Error::unsupported(
                "selected Mellum layers exceed available CUDA memory",
            ));
        }
        let host_guard = cpu.enter()?;
        let device_guard = gpu.enter()?;
        let mut host = Loader {
            gguf: &mut gguf,
            device: &cpu,
            file_type: config.file_type,
        };
        let embedding = host.embedding()?;
        let host_layers = host.stage(&config, 0..split)?;
        gpu.begin_weights()?;
        let mut device = Loader {
            gguf: &mut gguf,
            device: &gpu,
            file_type: config.file_type,
        };
        let output = device.output()?;
        let device_layers = device.stage(&config, split..LAYERS)?;
        gguf.finish()?;
        gpu.finish_weights()?;
        drop(device_guard);
        drop(host_guard);
        Ok(Self {
            cpu,
            gpu,
            embedding,
            host_layers,
            device_layers,
            output,
        })
    }

    pub(crate) fn gpu(&self) -> &Cuda {
        &self.gpu
    }

    pub(crate) fn max_decode_batch(&self) -> usize {
        if self.cpu.kernel() == crate::CpuKernel::Avx2Packed {
            2
        } else {
            1
        }
    }

    fn tile_sizes(&self, context: usize) -> (usize, usize) {
        let host = self.cpu.routed_tile(context).max(self.max_decode_batch());
        let device = self.gpu.routed_tile(context).min(host);
        (host, device)
    }
    pub(crate) fn context_limit(&self) -> usize {
        65_536
    }
    pub(crate) fn session_memory(&self, context: usize) -> WorkspaceMemory {
        let (host, device) = self.tile_sizes(context);
        self.host_layers
            .tile_memory(context, false, host)
            .plus(self.device_layers.tile_memory(context, true, device))
            .plus(super::execution::host_session())
    }
    pub(crate) fn workspace(&self, context: usize) -> Result<Box<HybridWorkspace>> {
        if !(1..=self.context_limit()).contains(&context) {
            return Err(Error::invalid(
                "mixed Mellum context exceeds placement limit",
            ));
        }
        let (host, device) = self.tile_sizes(context);
        Ok(Box::new(HybridWorkspace {
            host: self.host_layers.tile_workspace(&self.cpu, context, host)?,
            device: self
                .device_layers
                .tile_workspace(&self.gpu, context, device)?,
        }))
    }

    pub(crate) fn evaluate(
        &self,
        tokens: &[u32],
        start: usize,
        work: &mut HybridWorkspace,
        host: Option<&mut [f32]>,
        greedy: bool,
    ) -> Result<Option<u32>> {
        self.forward(tokens, start, work)?;
        let _guard = self.gpu.enter()?;
        self.device_layers
            .read_output(&self.gpu, &self.output, &mut work.device, host, greedy)
    }

    pub(super) fn forward(
        &self,
        tokens: &[u32],
        start: usize,
        work: &mut HybridWorkspace,
    ) -> Result<()> {
        #[cfg(test)]
        if pipeline::enabled() && tokens.len() >= 2 * work.host.tile_capacity() {
            return self.forward_pipelined(tokens, start, work);
        }
        let _host_guard = self.cpu.enter()?;
        let _device_guard = self.gpu.enter()?;
        let mut position = start;
        for ids in tokens.chunks(work.host.tile_capacity()) {
            self.host_layers.tile(
                &self.cpu,
                Some(&self.embedding),
                ids,
                position,
                &mut work.host,
            )?;
            // The CPU groups more tokens per expert while the CUDA stage
            // retains its own launch shape and KV budget. Transfer only
            // the real hidden rows, in the original causal order.
            let tile = work.device.tile_capacity();
            let rows = &work.host.hidden[..ids.len() * WIDTH];
            for (device_ids, hidden) in ids.chunks(tile).zip(rows.chunks(tile * WIDTH)) {
                self.gpu.upload_hidden(&mut work.device.hidden, hidden)?;
                self.device_layers
                    .tile(&self.gpu, None, device_ids, position, &mut work.device)?;
                position += device_ids.len();
            }
        }
        Ok(())
    }

    pub(crate) fn decode_pair(
        &self,
        tokens: [u32; 2],
        positions: [usize; 2],
        a: &mut HybridWorkspace,
        b: &mut HybridWorkspace,
        outputs: [&mut [f32]; 2],
        greedy: [bool; 2],
    ) -> Result<[Option<u32>; 2]> {
        let _host_guard = self.cpu.enter()?;
        let _device_guard = self.gpu.enter()?;
        for (i, w) in [&mut *a, &mut *b].into_iter().enumerate() {
            self.host_layers.step(
                &self.cpu,
                Some(&self.embedding),
                tokens[i],
                positions[i],
                &mut w.host,
            )?;
        }
        a.host.hidden[WIDTH..2 * WIDTH].copy_from_slice(&b.host.hidden[..WIDTH]);
        self.gpu
            .upload_hidden(&mut a.device.hidden, &a.host.hidden[..2 * WIDTH])?;
        self.device_layers.decode_pair(
            &self.gpu,
            &self.output,
            tokens,
            positions,
            &mut a.device,
            &mut b.device,
            outputs,
            greedy,
        )
    }
}

impl HybridWorkspace {
    pub(crate) fn tile_capacity(&self) -> usize {
        self.device.tile_capacity()
    }
}
