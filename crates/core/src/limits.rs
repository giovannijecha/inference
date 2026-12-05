/// Verified upper bound for sequence positions on native backends. Also
/// passed to the CUDA compiler for the bounded long-attention scratch arrays.
pub(crate) const MAX_CONTEXT_TOKENS: usize = 4096;
