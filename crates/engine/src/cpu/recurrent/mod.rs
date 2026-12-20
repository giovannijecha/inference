//! CPU recurrent state primitives: short causal depthwise convolution and Gated DeltaNet.

pub(crate) mod deltanet;
pub(crate) mod dilated_conv;
pub(crate) mod short_conv;

pub(crate) use deltanet::CpuDeltaState;
pub(crate) use short_conv::ShortConv;
