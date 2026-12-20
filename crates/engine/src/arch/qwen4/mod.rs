//! Qwen4 (`qwen4exp`) architecture adapter: 4-stream Hyper-Connections,
//! hybrid Gated DeltaNet + Full GQA QSA sparse attention, lazy disk-backed PLE,
//! beyond-memory 256-expert routed MoE + shared expert, and native `blk.40` MTP.

#[cfg(feature = "cuda")]
mod admission;
#[cfg(all(test, feature = "cuda"))]
mod admission_tests;
mod config;
mod execution;
#[cfg(feature = "cuda")]
mod footprint;
mod graph;
mod moe;
mod mtp;
mod mtp_adaptive;
mod mtp_step;
mod mtp_verify;
mod ops;
mod ops_cpu;
#[cfg(feature = "cuda")]
mod ops_cuda;
#[cfg(feature = "cuda")]
mod ops_cuda_sparse;
mod ple;
mod policy;
#[cfg(feature = "cuda")]
mod prefix_disk;
mod weights;
#[cfg(feature = "cuda")]
mod weights_cuda;
mod workspace;

#[cfg(test)]
mod gguf_fixture;
#[cfg(all(test, feature = "cuda"))]
mod policy_cuda_tests;
#[cfg(test)]
mod policy_tests;
#[cfg(test)]
mod tests;

pub(crate) use config::{Config, LayerKind};
pub(crate) use weights::Network;
pub(crate) use workspace::Workspace;

/// Fixed arithmetic shape shared by all balanced CUDA placements.
pub(super) const PREFILL_TILE: usize = 1024;
