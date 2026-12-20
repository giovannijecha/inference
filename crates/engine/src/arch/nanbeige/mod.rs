//! Nanbeige looped dense transformer architecture adapter (`nanbeige`).
//!
//! Composes the shared `LoopSpec`, `Ops`/`DeviceBackend` projections, NeoX/Llama
//! RoPE, and unified `PagedKvArena` (`F32`/`F16`/`Q8_0`/`Q4_0`) with zero-copy
//! Radix prefix caching, SSD prefix caching, continuous batching, and lossless
//! adaptive n-gram speculation.

#[cfg(all(test, feature = "cuda"))]
mod budget_tests;
#[cfg(all(test, feature = "cuda"))]
mod cap_tests;
mod config;
#[cfg(all(test, feature = "cuda"))]
mod contention_tests;
#[cfg(feature = "cuda")]
mod cuda_batch;
#[cfg(feature = "cuda")]
mod cuda_pool;
#[cfg(feature = "cuda")]
mod cuda_prefill_batch;
#[cfg(feature = "cuda")]
mod cuda_scratch;
#[cfg(feature = "cuda")]
mod cuda_scratch_alloc;
mod execution;
#[cfg(feature = "cuda")]
mod execution_cuda;
#[cfg(all(test, feature = "cuda"))]
mod graph_id_tests;
#[cfg(all(test, feature = "cuda"))]
mod packing_tests;
#[cfg(all(test, feature = "cuda"))]
mod prefill_budget_tests;
#[cfg(feature = "cuda")]
mod prefill_plan;
#[cfg(all(test, feature = "cuda"))]
mod prefill_plan_tests;
#[cfg(feature = "cuda")]
mod prefix_disk;
mod safetensors;
#[cfg(all(test, feature = "cuda"))]
mod scratch_race_tests;
#[cfg(feature = "cuda")]
mod speculative;
#[cfg(test)]
mod tests;
#[cfg(all(test, feature = "cuda"))]
mod transitions;
mod weights;
mod workspace;

pub(crate) use config::Config;
pub(crate) use weights::Network;
pub(crate) use workspace::CpuWorkspace;
#[cfg(feature = "cuda")]
pub(crate) use workspace::CudaWorkspace;
