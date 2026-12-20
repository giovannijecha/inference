//! Inkling 2 (`inkling2_loop`) looped MoE architecture adapter.
//!
//! Composes shared `LoopSpec`, generic Block AttnRes, static/dynamic causal
//! short convolutions, ring-wrapped window + linear global relative-bias paged
//! attention (`F32`/`F16`/`Q8_0`/`Q4_0`), and offloaded NVFP4/Q8_0 SiTU MoE.

mod config;
mod cpu_ops;
#[cfg(feature = "cuda")]
mod cuda_batch;
#[cfg(feature = "cuda")]
mod cuda_graph;
#[cfg(all(test, feature = "cuda"))]
mod cuda_graph_safety_tests;
#[cfg(all(test, feature = "cuda"))]
mod cuda_graph_tests;
#[cfg(feature = "cuda")]
mod cuda_ops;
#[cfg(feature = "cuda")]
mod cuda_outer_graph;
#[cfg(all(test, feature = "cuda"))]
mod cuda_outer_graph_tests;
#[cfg(feature = "cuda")]
mod cuda_pool;
mod execution;
#[cfg(feature = "cuda")]
mod execution_cuda;
#[cfg(feature = "cuda")]
mod prefix_disk;
#[cfg(all(test, feature = "cuda"))]
mod prefix_recovery_tests;
#[cfg(all(test, feature = "cuda"))]
mod softcap_sampling_tests;
#[cfg(test)]
mod test_fixtures;
#[cfg(test)]
mod tests;
mod weights;
#[cfg(feature = "cuda")]
mod weights_cuda;
mod workspace;

pub(crate) use config::Config;
pub(crate) use weights::Network;
pub(crate) use workspace::CpuWorkspace;
#[cfg(feature = "cuda")]
pub(crate) use workspace::CudaWorkspace;
