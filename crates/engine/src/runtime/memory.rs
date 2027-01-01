//! Conservative reservation sizes for a bounded local scheduler.

use super::Model;
use crate::{Error, Result, WorkspaceMemory};

impl Model {
    /// Conservative upper bound on one session's state and maximum native
    /// tile scratch, including host logits/sampling and text state.
    pub fn session_memory(&self, context: usize) -> Result<WorkspaceMemory> {
        self.check_reservation_shape(context, 1)?;
        self.network
            .session_memory(context, self.tokenizer.vocab_size())
    }

    /// Bound model-owned shared workspace storage, including a CUDA idle
    /// session, the packing arena, and cached cohort shapes up to `batch`.
    pub fn shared_memory(&self, context: usize, batch: usize) -> Result<WorkspaceMemory> {
        self.check_reservation_shape(context, batch)?;
        Ok(self.network.shared_memory(context, batch))
    }

    fn check_reservation_shape(&self, context: usize, batch: usize) -> Result<()> {
        if context == 0
            || context > self.context_limit()
            || batch == 0
            || batch > self.max_decode_batch()
        {
            Err(Error::invalid(
                "workspace reservation exceeds verified context or batch",
            ))
        } else {
            Ok(())
        }
    }
}
