# Architecture

Inference is a local-first native engine. Its implementation is deliberately
small: add a component when it has a concrete responsibility, and keep one
shared execution engine across models, devices, and clients.

## Source layout

The product consists of three crates. `inference-control` configures one
`inference-server` over `inference-engine`. The engine has no dependency on
the service or command line. All workspace dependencies are local.

| Path | Responsibility |
|---|---|
| `crates/engine/src/format/` | Validate container metadata, tensor storage and mapped files. |
| `crates/engine/src/ops/` | Shapes, layouts, quantization and backend contracts. |
| `crates/engine/src/cpu/` | Compute teams, affinity, projections, attention and recurrent operations. |
| `crates/engine/src/cuda/` | Driver, buffers, kernels, transfers, graphs, cohort execution and sampling. |
| `crates/engine/src/arch/` | Identify architectures, bind weights and express layer order, state layout and device recipes. |
| `crates/engine/src/runtime/` | Load, place and execute models. Own session lifetime, batches, turns, sampling and speculative verification. |
| `crates/engine/src/runtime/kv/` | Manage pages, Radix prefixes, integrity and the persistent cache. |
| `crates/engine/src/tokenizer/`, `prompt/`, `json/` | Tokenization, verified templates, tool syntax, grammar constraints and bounded JSON parsing. |
| `crates/server/src/api/` | Parse requests, route calls and encode responses for each supported API. |
| `crates/server/src/scheduler/` | Admission, memory reservations, mixed turns, batching, cancellation and backpressure. |
| `crates/server/src/registry/` | Lazy loading, pinned models, memory limits, LRU and idle expiry. |
| `crates/server/src/transport/` | HTTP framing, connections, channels and SSE delivery. |
| `crates/control/` | Read settings, manage credentials and model files, and operate the service through the `inference` binary. |
| [`tools/`](../tools/README.md) | Separate development binaries for raw generation, tokenization, benchmarks and verification. |

## Shared execution contracts

The loader selects a typed architecture binding once. Runtime code operates
on the bound network and session state. Adapters define physical layers,
logical passes, attention windows and the tensors needed for each pass.
The backend owns reusable buffers and operations. It can reuse a captured
graph only with compatible shapes, lane metadata and stable addresses.
Packed prefill invalidates the previously uploaded sequence layout before
returning to single or batched decode.

A disk prefix describes ordered KV slices and architecture-specific
checkpoints. The runtime validates and transfers these through a common
save and restore path. Recurrent state, window rings, sparse indexes and
draft state follow the recipe that produced them. For the sparse MoE
adapter, the disk key includes the prefill tile and per-layer expert
placement. A previous arithmetic layout cannot supply a hit under a new key.
The windowed MoE planner reserves space for scratch and expert transfers
before allocating optional KV pages and limits ring storage by lane count.

Draft computation may use prompt lookup or native draft weights. The
runtime owns acceptance, pending tokens, the output budget and rollback.
Each adapter supplies the operations needed to restore its own state.

## Execution

A model opens a local GGUF or Safetensors checkpoint, validates the container
and architecture metadata as untrusted input, and binds the associated
tokenizer, optional verified chat profile, and weight tensors. Each session
shares immutable weights and owns its sequence position, scratch allocations,
and layer state. Prefill consumes a token sequence; decode advances it by one
token. Generation selects from the resulting logits.

Architecture adapters in `crates/engine/src/arch/` (`lfm3`, `nanbeige`, `inkling`, `qwen4`)
compose generic operations through the shared `Ops`, `DeviceBackend`, and
`LoopSpec` contracts. Backends contain zero model-specific modules or kernel names:
- **LFM3** composes gated short convolutions (`recurrent/`), grouped-query
  global and sliding attention (`attention/`), and gated FFN (`projection/`).
- **Nanbeige** composes `LoopSpec` (22 physical layers looped 2× into 44
  logical layers), NeoX/Llama RoPE, GQA `D=128` warp-local register-`P`
  FlashAttention-2 prefill and dynamic split-KV paged decode (`F32`/`F16`/`Q8_0`/`Q4_0`),
  raw `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`BF16` projections across both GGUF and
  Safetensors checkpoints, Radix & SSD prefix caching, CUDA-Graph continuous
  batching capacity (`C = 1..16`; see [Models](MODELS.md) for 0.1.0 verified
  workloads), and adaptive n-gram speculation.
- **Inkling 2** composes `LoopSpec` (24 physical layers with core `6..18`
  looped 3× into 48 logical layers), Block AttnRes (`elementwise/attn_res.cuh`),
  low-rank loop control gates, static and dynamic causal short convolutions
  (`depth_conv.rs`), ring-wrapped sliding (`1,024`) + linear global
  relative-bias paged GQA (`rel_paged_{decode,prefill}_d128.cuh`, keeping a
  `>= Q8_0` floor on fixed window rings while scaling global layers across
  `F16`/`Q8_0`/`Q4_0`), execution-weighted `PlacementPlanner` (`3×` core
  resident + outer `DisjointExpertCache` pinned-RAM GPU LRU), pooled shared
  `CudaScratch` (avoiding per-session scratch duplication at `C = 16`), hardware
  Blackwell `NVFP4` + `Q8_0` SiTU routed MoE (`situ_moe.rs`), Radix & SSD
  prefix caching, and continuous batching capacity up to `C = 16` (see
  [Models](MODELS.md) for 0.1.0 verified workloads).
- **Qwen4** composes Hyper-Connections (`elementwise/`), lazy disk-backed
  per-layer embeddings (`LazyTensor` + direct-mapped `65,536`-slot hot PLE cache
  + persistent 8-worker parallel NVMe `PleIoPool` + `ple_gate_value`), Gated DeltaNet
  (`recurrent/deltanet`, 8-warp register-resident decode + multi-token snapshot
  decode, F32 recurrent state), F16 Tensor-Core Lightning sparse-indexer gated
  GQA with spill-free batched `paged_sparse_attn_q4_gqa4` and indexer-driven
  tiered sparse KV (`Vram`, `PinnedHost`, or `SsdBacked` up to full native
  `1,048,576` context), beyond-memory 256-expert routed MoE (`IQ3_XXS`/`IQ3_S`/
  `IQ4_XS`/`Q4_K` with expert-bucketed `dp4a`, per-layer zero-D2H `ram_mirror`
  upgrades, double-buffered PCIe streaming, and 20-bit TF32 Tensor-Core grouped
  MoE), and opt-in built-in `blk.40` MTP overlapping CPU PLE lookups with
  async GPU draft execution (state rollback and MTP-isolated SSD prefix
  persistence; Qwen4 CUDA `balanced` defaults to target-only `off` when
  speculation and MTP depth are omitted and rejects setter reactivation on
  `off`/`ngram`, while explicit `auto`, `mtp`, or depth-only `auto` remain
  available through library `LoadOptions` and `inference-tools` `run`).

See [Models](MODELS.md) for verified configurations.

The CPU backend preserves the selected kernel (`Scalar`, `Avx2Packed`, or
`AvxVnni`) and can own a persistent spin-barrier team of compute threads
(`CpuConfig`). Independent output-row groups and long-context attention heads
use the team while sharing one prepared input panel. Optional affinity maps
threads to distinct logical CPUs without guessing heterogeneous topology.

The CUDA backend owns weights, activation scratch, recurrent/convolution
history, KV caches, rotary coefficients, logit computation, and device-side
greedy and seeded top-k/top-p sampling. Only token IDs, validated metadata,
control descriptors, and explicitly requested full logits cross the host
boundary. Single-token decode and repeated prefill shapes can be captured as
CUDA graphs with control descriptors updated separately per replay. Weight
matrices live in bounded immutable arenas; an idle workspace may be recycled at
matching capacity. Profiling executes direct launches. A device or evaluation
error is explicit and poisons any session whose state may have been partially
advanced.

CUDA decode cohorts evaluate two to sixteen independent sessions on one loaded
model, sharing weight reads across lanes via zero-spill small-batch `dp4a`/BF16
decode kernels, batched F16 attention, batched CUDA graph replay, and device-side
greedy or seeded top-k/top-p sampling while isolating per-lane controls and
state. Packed CPU LFM3 decode supports two independent lanes sharing packed
weight reads. Single-lane decode always uses the single-sequence path.
`inference-server` serializes model compute through a single scheduler owner;
direct Rust library callers sharing one `Arc<Model>` on CUDA must serialize
CUDA calls across sessions in 0.1.0 because shared decode packing buffers are
not cross-thread synchronized.

Attention layers store KV state in fixed-size blocks (`B = 16` tokens) managed
by a shared block pool (`runtime/kv/`). A content-addressed Radix prefix cache
chains 128-bit SplitMix64 hashes across aligned 16-token blocks and pairs them
with synchronized recurrent/sliding checkpoints (DeltaNet, ShortConv, sliding
attention, PLE, and Qwen4 `blk.40` MTP state) at shared chat prefix boundaries.
For prefixes of at least `1,024` tokens, an opt-out persistent SSD prefix cache
(`runtime/kv/disk_cache*`) coalesces contiguous paged-KV D2H/H2D transfers
(`cuda/kv_disk.rs`) and flushes completed turns asynchronously via a bounded
background writer (`disk_cache_bg.rs`, `MAX_INFLIGHT = 1`, `32 MiB` channel cap,
explicit `pending`/`dropped`/`errors` counters in `/health`) so SSD I/O never
blocks TTFT or concurrent decode. On disk it stores chained SHA-256 block keys,
automatic periodic and near-tail (`save_boundary - 128`) recurrent checkpoints
when aligned `save_boundary >= 4,096` tokens (`prompt.len() >= 4,097`; below
`4,096` only automatic periodic/near-tail planning is omitted, while retained
aligned prefixes, available RAM Radix entries, older disk prefixes, and caller
prefix hints via `with_prefix_hint` remain reusable when leading aligned blocks
match), and 4 MiB-aligned bulk KV extents with 128-bit per-chunk integrity
tags, LRU budget eviction, untrusted-file quarantine, and
`POSIX_FADV_DONTNEED` page-cache hygiene on Linux.

## Generation and conversation

Raw and streaming generation share one token loop (`runtime/generation.rs`).
`GenerationOptions` sets the token budget and `SamplingOptions` sets
temperature, top-k, top-p, and seed. Greedy selection retains the exact
lower-ID tie policy; sampled selection applies max-shifted weights, top-k then
nucleus filtering, and a deterministic per-request PRNG on both CPU and GPU.
Optional `JsonConstraint` masks logits according to a compiled JSON Schema
grammar (`prompt/grammar/`).

`Model::conversation` builds a conversation over a fixed-capacity `Session`
using the model's verified chat template (`prompt/template/`). Multi-turn
conversations reuse cached KV state when the prefix matches and rewind or
replay cleanly when framing changes (such as reasoning-history reframing).
The synchronous conversation API and the server scheduler advance the same
cooperative turn state machine.

`GenerationEvent` exposes phase/ID boundaries, and `StreamEvent` emits complete
UTF-8 chunks whose concatenation matches final decoded text. Rejected input or
sampling settings do not mutate committed state; an error during evaluation or
streaming invalidates the live conversation until explicit reset.

## Local service

`crates/control` reads [settings](CONTROL.md), manages credentials and
persists catalog changes. Only an explicit pull invokes system curl for
HTTPS. The engine provides SHA-256 verification. `crates/server` owns HTTP
framing, authentication, admission and a single registry for zero or more
named models. The default listener is IPv4 loopback. Private LAN access
requires an inference credential. A distinct token protects administration,
metrics and detailed health. Chat Completions, Responses and Messages use
the same scheduler. Each resident has its own RAM cache and disk namespace.
Clients resubmit history on every request.

The scheduler admits requests under one active limit. A pinned future
owns a model handle and all turns borrowing that model. A single owner
polls one ready group at a time in round-robin order. No model-specific
compute threads or unsafe lifetime extensions are needed. Releasing a
group makes its model eligible for idle expiry or LRU eviction.

Request parsing validates bounded HTTP/1.1 framing (including
`Expect: 100-continue`) in `transport/` and JSON limits in the engine before invoking the
shared conversation and generation core. When the planner admits concurrent turns, one compute owner interleaves ready mixed-endpoint
decode cohorts (`Conversation` and `ConstrainedTurn`, up to 16 lanes on CUDA)
with bounded chunked-prefill quantums (coalescing singleton prefill arrivals
during active decode cohorts to protect inter-token tail latency) while bounded
I/O workers isolate socket backpressure. Admission
accounts for weights, per-session state, cohort scratch, and memory headroom;
overload, budget exhaustion, and pinned-model conflicts fail explicitly (`409`,
`429`, `503`) without silently changing placement or precision.
See [Local API](API.md) for the exact contract.

## Numerical policy

Inference exposes two explicit compute profiles (`ComputeProfile`):

- **`balanced` (default)**: Fast arithmetic calibrated against full-vocabulary
  references on supported models (see [Models](MODELS.md) and
  [Performance](PERFORMANCE.md)). On CUDA (`CudaCompute::Balanced`), dense and
  routed projections use single-pass `Q8_1` INT8 Tensor-Core MMA (`mmq_*`),
  `dp4a` GEMV, BF16/TF32 Tensor-Core MMA, F32-activation grouped MoE for
  IQ/offloaded experts, F16 Tensor-Core attention with F16/`Q4_0` paged KV, and
  chunked WY DeltaNet (retaining F32 precision for routers, hyper-connections,
  and Qwen4 DeltaNet state). On CPU (`CpuKernel::AvxVnni`), Q8_0 projections and
  offloaded host-RAM MoE layers (`Q8_0`/`Q4_K`/`IQ4_XS`/`IQ3_S`/`IQ3_XXS`) use
  single-pass AVX-VNNI (`dpbusd`) with SIMD elementwise ops.
- **`strict` (explicit verification & reference profile)**: F32 activations and
  KV state. On CPU, `Scalar` is the correctness oracle and
  `Avx2Packed` preserves exact scalar accumulation order in serial and multicore
  execution. On CUDA, `F32` retains F32 projection inputs (with compensated
  tensor-core arithmetic and F32 residual correction for batches), F32 KV
  caches, and F32 recurrent state.

On CPU the settings loader selects AVX-VNNI when available for
`balanced`, otherwise scalar. The `strict` default is scalar. An explicit
CPU kernel overrides this selection. A CUDA request requires a CUDA build
and compatible hardware. Cache identity includes arithmetic placement
where moving expert computations between devices changes logits.

## Build and verification

The CUDA build compiles device sources in
`crates/engine/src/cuda/kernels/` to PTX with Clang's NVPTX backend (dual strict
and fast-math PTX modules) and loads them through the system CUDA driver.
CPU-only builds require neither the CUDA driver nor a device compiler.
External inference runtimes may be used as independent verification references,
never as hidden native dependencies.

Keep unsupported configurations explicit, validate artifacts before execution,
and measure populated context separately from configured capacity. Numerical
checks precede optimizations. No client should own a second model execution
implementation.
