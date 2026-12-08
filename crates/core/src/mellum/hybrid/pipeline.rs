//! Bounded CPU-prefix / CUDA-suffix prefill overlap, preserving tile order.

use super::*;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc::sync_channel,
};

static ACTIVE: AtomicBool = AtomicBool::new(false);

pub(super) fn enabled() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

struct Packet {
    offset: usize,
    count: usize,
    hidden: Vec<f32>,
}

impl Hybrid {
    pub(super) fn forward_pipelined(
        &self,
        tokens: &[u32],
        start: usize,
        work: &mut HybridWorkspace,
    ) -> Result<()> {
        let HybridWorkspace { host, device } = work;
        let host_tile = host.tile_capacity();
        let device_tile = device.tile_capacity();
        let cpu = &self.cpu;
        let embedding = &self.embedding;
        let host_layers = &self.host_layers;
        let (free_tx, free_rx) = sync_channel::<Vec<f32>>(2);
        let (ready_tx, ready_rx) = sync_channel::<Packet>(1);
        for _ in 0..2 {
            free_tx
                .send(vec![0.0; host_tile * WIDTH])
                .map_err(|_| Error::invalid("Mellum prefill buffer initialization"))?;
        }
        std::thread::scope(|scope| {
            // Each CPU state is mutated only on the producer; CUDA state is
            // owned by the calling thread and consumes packets monotonically.
            let producer = scope.spawn(move || -> Result<()> {
                let _host_guard = cpu.enter()?;
                let mut offset = 0;
                for ids in tokens.chunks(host_tile) {
                    let mut hidden = free_rx
                        .recv()
                        .map_err(|_| Error::invalid("Mellum prefill consumer stopped"))?;
                    host_layers.tile(cpu, Some(embedding), ids, start + offset, host)?;
                    hidden[..ids.len() * WIDTH].copy_from_slice(&host.hidden[..ids.len() * WIDTH]);
                    ready_tx
                        .send(Packet {
                            offset,
                            count: ids.len(),
                            hidden,
                        })
                        .map_err(|_| Error::invalid("Mellum prefill consumer stopped"))?;
                    offset += ids.len();
                }
                Ok(())
            });
            let consumed = (|| -> Result<usize> {
                let _device_guard = self.gpu.enter()?;
                let mut offset = 0;
                while let Ok(packet) = ready_rx.recv() {
                    if packet.offset != offset
                        || packet.count == 0
                        || offset
                            .checked_add(packet.count)
                            .is_none_or(|end| end > tokens.len())
                    {
                        return Err(Error::invalid("Mellum prefill packet order"));
                    }
                    let end = offset + packet.count;
                    let rows = &packet.hidden[..packet.count * WIDTH];
                    for (ids, hidden) in tokens[offset..end]
                        .chunks(device_tile)
                        .zip(rows.chunks(device_tile * WIDTH))
                    {
                        self.gpu.upload_hidden(&mut device.hidden, hidden)?;
                        self.device_layers
                            .tile(&self.gpu, None, ids, start + offset, device)?;
                        offset += ids.len();
                    }
                    // upload_hidden copies synchronously; the packet can safely
                    // be reused even while the subsequent GPU kernels execute.
                    let _ = free_tx.send(packet.hidden);
                }
                Ok(offset)
            })();
            // Dropping both endpoints on error unblocks any producer wait.
            drop(ready_rx);
            drop(free_tx);
            let produced = producer
                .join()
                .map_err(|_| Error::invalid("Mellum prefill producer panicked"))?;
            let completed = consumed?;
            produced?;
            if completed != tokens.len() {
                return Err(Error::invalid("Mellum prefill producer stopped early"));
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests;
