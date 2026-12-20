//! CUDA recurrent state primitives (Gated DeltaNet and dilated causal conv).

pub(in crate::cuda) mod deltanet;
mod dilated_conv;

pub(crate) use deltanet::CudaDeltaState;
