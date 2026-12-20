//! Reservation bounds derived from the loaded LFM3 dimensions and tile size.

use super::{Network, config::LayerKind};
use crate::{WorkspaceMemory, ops::Ops};

const MIB: usize = 1024 * 1024;

impl<D: Ops> Network<D> {
    fn state_bytes(&self, context: usize) -> usize {
        let c = &self.config;
        c.kinds
            .iter()
            .map(|kind| match kind {
                LayerKind::ShortConv => c.width * c.taps * 4,
                LayerKind::SlidingAttention => 2 * context.min(c.window) * c.heads.kv_width() * 4,
                _ => 2 * context * c.heads.kv_width() * 4,
            })
            .sum()
    }

    fn max_columns(&self) -> usize {
        self.config
            .width
            .max(self.config.hidden)
            .max(self.config.heads.query_width())
    }

    /// Sum even CUDA arena views whose lifetimes do not overlap. This is a
    /// bound, deliberately not a claim of actual allocator consumption.
    fn activation_bytes(
        &self,
        context: usize,
        count: usize,
        cuda: bool,
        independent: bool,
    ) -> usize {
        let c = &self.config;
        let h = c.heads;
        let row = 7 * c.width
            + 2 * c.hidden
            + 2 * h.query_width()
            + 2 * h.kv_width()
            + h.query
            + 2 * h.width;
        let mut bytes = row * count * 4;
        if cuda {
            let score_lanes = if independent { count } else { 1 };
            bytes += score_lanes * h.query * context.div_ceil(64) * (h.width + 2) * 4;
            // Bound balanced Q8_1 activation packing scratch alongside layer buffers.
            let encoded_rows = count.next_multiple_of(8);
            bytes += 3
                * encoded_rows
                * (self.max_columns().next_multiple_of(32) + c.width.next_multiple_of(32));
            bytes += 64 * c.kinds.len() * count + 4096;
        } else {
            bytes += context * 4;
        }
        bytes
    }

    pub(crate) fn session_memory(&self, context: usize, cuda: bool) -> WorkspaceMemory {
        let tile = self.device.tile_size(context).capacity;
        let state = self.state_bytes(context);
        let scratch = self.activation_bytes(context, tile, cuda, false);
        // Host vocabulary scores, worst-case sampler candidates, framed IDs
        // and decoded/serialized output for the bounded checkpoint profile.
        let host = self.vocab * 40 + 4 * MIB;
        if cuda {
            let decode = self.activation_bytes(context, 1, true, false);
            let logits = self.vocab * 4 + 4 * 1024;
            WorkspaceMemory {
                host,
                device: state + scratch + decode + logits,
            }
        } else {
            WorkspaceMemory {
                host: host + state + scratch,
                device: 0,
            }
        }
    }

    pub(crate) fn shared_memory(
        &self,
        context: usize,
        batch: usize,
        cuda: bool,
    ) -> WorkspaceMemory {
        let tile = self.device.tile_size(context).capacity;
        if !cuda {
            // Packed input panel and bounded per-worker row accumulators.
            let cohort = if batch > 1 {
                // A joint output projection needs two vocabularies. A
                // context of one also needs two-row scratch (normally the
                // larger existing session already owns that scratch).
                2 * self.vocab * 4
                    + if context == 1 {
                        self.activation_bytes(context, 2, false, true)
                    } else {
                        0
                    }
            } else {
                0
            };
            return WorkspaceMemory {
                host: tile * self.max_columns() * 4 + MIB + cohort,
                device: 0,
            };
        }
        // When `batch == 1`, the single active session takes the pooled workspace
        // directly (zero concurrent second copy). Reserve an extra dormant slot
        // only when batched concurrency (`batch > 1`) is enabled.
        let mut memory = if batch <= 1 {
            WorkspaceMemory::default()
        } else {
            self.session_memory(context, true)
        };
        // Strict batch packing has five byte planes, F32 residuals and two
        // metadata arrays. Reserve it for both explicit compute profiles.
        memory.device +=
            tile.max(batch).next_multiple_of(8) * self.max_columns().next_multiple_of(32) * 10;
        for count in 2..=batch {
            memory.device += self.activation_bytes(context, count, true, true)
                + count * (self.vocab * 4 + 4 * 1024);
        }
        memory
    }
}
