# Architecture

Inference keeps one execution engine for every model, device and client. A
component exists only when it has a concrete responsibility. This page
explains how the parts fit together; exact client contracts are in
[HTTP API](API.md), settings in [Control](CONTROL.md) and per-model scope in
[Models](MODELS.md).

## Crates

```text
inference (crates/control) ──▶ inference-server ──▶ inference-engine ◀── inference-tools (tools/)
```

- **`inference-engine`** loads checkpoints and runs them. It has no dependency
  on the service or the command line.
- **`inference-server`** owns HTTP, authentication, admission, scheduling and
  the model registry.
- **`inference-control`** builds the `inference` executable. It reads
  settings, manages credentials and artifacts, and wires one server over the
  engine.
- **`inference-tools`** holds separate development binaries. See
  [Development tools](../tools/README.md).

All workspace dependencies are local; there are no external crates.

| Path | Responsibility |
|---|---|
| `crates/engine/src/format/` | Validate container metadata, tensor storage and mapped files. Decode stored weight rows for loaders and CPU kernels. |
| `crates/engine/src/ops/` | Shapes, layouts, quantization and backend contracts. |
| `crates/engine/src/cpu/` | Compute teams, affinity, projections, attention and recurrent operations. |
| `crates/engine/src/cuda/` | Driver, buffers, kernels, transfers, graphs, cohort execution and sampling. |
| `crates/engine/src/arch/` | Identify architectures, bind weights and express layer order, state layout and device recipes. |
| `crates/engine/src/runtime/` | Probe devices, load models and coordinate sessions, batches, turns and generation. |
| `crates/engine/src/execution/` | Share layer traversal, workspace sizing, output modes, sampling and speculative verification across adapters. |
| `crates/engine/src/placement/` | Describe hardware budgets and compute placement plans without opening devices. |
| `crates/engine/src/kv/` | Manage pages, Radix prefixes, integrity and the persistent cache. |
| `crates/engine/src/tokenizer/`, `prompt/`, `json/` | Tokenization, verified templates, tool syntax, grammar constraints and bounded JSON parsing. |
| `crates/server/src/api/` | Parse requests, route calls and encode responses for each supported API. |
| `crates/server/src/scheduler/` | Admission, memory reservations, mixed turns, batching, cancellation and backpressure. |
| `crates/server/src/registry/` | Lazy loading, pinned models, memory limits, LRU eviction and optional idle expiry. |
| `crates/server/src/transport/` | HTTP framing, connections, channels and SSE delivery. |
| `crates/control/` | Settings, credentials, model files and the `inference` commands. |
| [`tools/`](../tools/README.md) | Development binaries for raw generation, tokenization, benchmarks and verification. |

## Life of a request

1. **Transport.** `transport/` reads one bounded HTTP/1.1 request (including
   `Expect: 100-continue`), checks the listener and `Host` header, and
   extracts the credential. The server authorizes the request before it looks
   up a model ID or touches the registry. Bounded I/O workers isolate socket
   backpressure from computation.
2. **Parsing.** `api/` validates the body for Chat Completions, Responses or
   Messages with the engine's bounded JSON parser and translates it into one
   shared chat turn.
3. **Registry.** The registry finds the model ID, loads the model if needed
   (possibly evicting idle models first) and pins it while work is active.
4. **Admission.** The scheduler reserves memory for the session, accounting
   for weights, per-session state, cohort scratch and headroom. Overload,
   budget exhaustion and pinned-model conflicts fail explicitly (`409`, `429`,
   `503`) without silently changing placement or precision.
5. **Execution.** One compute owner interleaves ready decode cohorts from all
   three APIs (up to 16 lanes on CUDA) with bounded chunks of prefill.
   Singleton prefill arrivals are coalesced during active decode to protect
   inter-token latency.
6. **Delivery.** Output streams as complete UTF-8 chunks. Each route encodes
   them in its own wire format and terminal event.

## Engine

The runtime depends on architecture adapters, not the reverse. Adapters and
backends use shared contracts without owning `Model` or `Session`. The public
`tools` entry points pass tokenizer and template data to the prompt formatter.

### Loading and sessions

A model opens a local GGUF or Safetensors checkpoint, validates the container
and architecture metadata as untrusted input, and binds the tokenizer, an
optional verified chat profile and the weight tensors. The loader selects a
typed architecture binding once; runtime code then works on the bound network
and session state.

Each session shares the immutable weights and owns its sequence position,
scratch allocations and layer state. Prefill consumes a token sequence;
decode advances it by one token; generation selects the next token from the
resulting logits.

### Architecture adapters

Adapters in `crates/engine/src/arch/` (`lfm3`, `nanbeige`, `inkling`,
`qwen4`) define physical layers, logical passes, attention windows and the
tensors needed for each pass. They compose generic operations through the
shared `Ops`, `DeviceBackend` and `LoopSpec` contracts. Backends contain no
model-specific modules or kernel names.

- **LFM3** composes gated short convolutions (`recurrent/`), grouped-query
  global and sliding attention (`attention/`) and a gated FFN
  (`projection/`).
- **Nanbeige** uses `LoopSpec` to loop 22 physical layers twice into 44
  logical layers, with NeoX/Llama RoPE; GQA (`D = 128`) with warp-local
  register-`P` FlashAttention-2 prefill and dynamic split-KV paged decode
  (`F32`, `F16`, `Q8_0`, `Q4_0`); raw `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0` and `BF16`
  projections from GGUF and Safetensors; Radix and SSD prefix caching;
  CUDA-Graph continuous batching capacity for `C = 1..16`; and adaptive n-gram
  speculation.
- **Inkling 2** uses `LoopSpec` to loop core layers `6..18` three times into
  48 logical layers, with Block AttnRes (`elementwise/attn_res.cuh`),
  low-rank loop control gates, static and dynamic causal short convolutions
  (`depth_conv.rs`), and ring-wrapped sliding (1,024) plus linear global
  relative-bias paged GQA (`rel_paged_{decode,prefill}_d128.cuh`). Window
  rings keep a `Q8_0` floor while global layers scale across `F16`, `Q8_0`
  and `Q4_0`. An execution-weighted `PlacementPlanner` keeps the looped core
  resident and serves outer experts from a `DisjointExpertCache` pinned-RAM
  GPU LRU. A pooled shared `CudaScratch` avoids per-session scratch
  duplication at `C = 16`. Routed MoE uses hardware Blackwell `NVFP4` plus
  `Q8_0` (`situ_moe.rs`), with Radix and SSD prefix caching and continuous
  batching capacity up to `C = 16`.
- **Qwen4** composes Hyper-Connections (`elementwise/`); lazy disk-backed
  per-layer embeddings (`LazyTensor`, a direct-mapped 65,536-slot hot PLE
  cache, a persistent 8-worker parallel NVMe `PleIoPool` and
  `ple_gate_value`); Gated DeltaNet (`recurrent/deltanet`, 8-warp
  register-resident decode and multi-token snapshot decode, F32 recurrent
  state); F16 Tensor-Core Lightning sparse-indexer gated GQA with spill-free
  batched `paged_sparse_attn_q4_gqa4` and indexer-driven tiered sparse KV
  (`Vram`, `PinnedHost` or `SsdBacked`, up to the native 1,048,576-token
  context); beyond-memory 256-expert routed MoE (`IQ3_XXS`, `IQ3_S`,
  `IQ4_XS`, `Q4_K`) with expert-bucketed `dp4a`, per-layer zero-D2H
  `ram_mirror` upgrades, double-buffered PCIe streaming and 20-bit TF32
  Tensor-Core grouped MoE; and opt-in built-in `blk.40` MTP that overlaps CPU
  PLE lookups with asynchronous GPU draft execution, with state rollback and
  MTP-isolated SSD prefix persistence. CUDA `balanced` defaults to
  target-only decoding when speculation and MTP depth are omitted, and
  rejects setter reactivation on `off` or `ngram`; explicit `auto`, `mtp` or
  depth-only `auto` remain available through library `LoadOptions` and the
  `inference-tools` `run` binary.

See [Models](MODELS.md) for which of these capabilities were verified with
real checkpoints in 0.1.0.

### Shared execution contracts

The backend owns reusable buffers and operations. It reuses a captured graph
only when shapes, lane metadata and addresses are compatible. Packed prefill
invalidates the previously uploaded sequence layout before returning to
single or batched decode.

A disk prefix describes ordered KV slices and architecture-specific
checkpoints. The runtime validates and transfers them through one save and
restore path. Recurrent state, window rings, sparse indexes and draft state
follow the recipe that produced them. For the sparse MoE adapter, the disk key
includes the prefill tile and per-layer expert placement, so a previous
arithmetic layout cannot supply a hit under a new key. The windowed MoE
planner reserves scratch and expert-transfer space before allocating
optional KV pages and limits ring storage by lane count.

Drafts may come from prompt lookup or native draft weights. The runtime owns
acceptance, pending tokens, the output budget and rollback; each adapter
supplies the operations that restore its own state.

### CPU backend

The CPU backend keeps the selected kernel (`Scalar`, `Avx2Packed` or
`AvxVnni`) and can own a persistent spin-barrier team of compute threads
(`CpuConfig`). Independent output-row groups and long-context attention heads
are spread across the team while sharing one prepared input panel. Optional
affinity maps threads to distinct logical CPUs without guessing
heterogeneous topology. Packed CPU LFM3 decode supports two independent lanes
that share packed weight reads.

### CUDA backend

The CUDA backend owns weights, activation scratch, recurrent and convolution
history, KV caches, rotary coefficients, logit computation, and device-side
greedy and seeded top-k/top-p sampling. Only token IDs, validated metadata,
control descriptors and explicitly requested full logits cross the host
boundary. Single-token decode and repeated prefill shapes can be captured as
CUDA graphs whose control descriptors are updated separately for each replay.
Weight matrices live in bounded immutable arenas, and an idle workspace may be
recycled at matching capacity. Profiling runs direct launches.

A device or evaluation error is reported explicitly and poisons any session
whose state may have advanced partially.

CUDA decode cohorts evaluate two to sixteen independent sessions on one loaded
model. They share weight reads across lanes through small-batch `dp4a` and
BF16 decode kernels, batched F16 attention, batched CUDA graph replay and
device-side sampling, while isolating each lane's controls and state.
Single-lane decode always uses the single-sequence path.

> **Concurrency contract.** `inference-server` serializes model compute
> through a single scheduler owner. Rust code that calls the engine directly
> and shares one `Arc<Model>` on CUDA across sessions must serialize its CUDA
> calls in 0.1.0, because the shared decode packing buffers are not
> synchronized across threads.

### KV storage and prefix caching

Attention layers store KV state in 16-token blocks from a shared block pool
(`kv/`). A content-addressed Radix prefix cache chains 128-bit
SplitMix64 hashes across aligned 16-token blocks and pairs them with
synchronized recurrent and sliding-window checkpoints (DeltaNet, ShortConv,
sliding attention, PLE and Qwen4 `blk.40` MTP state) at shared chat prefix
boundaries.

For prefixes of at least 1,024 tokens, an opt-out persistent SSD prefix cache
(`kv/disk_cache*`) coalesces contiguous paged-KV device-to-host and
host-to-device transfers (`cuda/kv_disk.rs`). Completed turns are flushed by a
bounded background writer (`disk_cache_bg.rs`, `MAX_INFLIGHT = 1`, 32 MiB
channel cap, with `pending`, `dropped` and `errors` counters in detailed
health) so SSD I/O does not block time to first token or concurrent decode.

On disk the cache stores chained SHA-256 block keys, 4 MiB-aligned bulk KV
extents with 128-bit per-chunk integrity tags, and automatic periodic and
near-tail (`save_boundary - 128`) recurrent checkpoints when the aligned save
boundary is at least 4,096 tokens (`prompt.len() >= 4,097`). Below 4,096 only
that automatic checkpoint planning is skipped: retained aligned prefixes, RAM
Radix entries, older disk prefixes and caller prefix hints (`with_prefix_hint`)
stay reusable when the leading aligned blocks match. The cache applies LRU
eviction within its budget, quarantines untrusted files and, on Linux, drops
written pages from the page cache with `POSIX_FADV_DONTNEED`. Client-side
guidance is in [prompt ordering](API.md#prompt-ordering-for-prefix-reuse).

### Generation and conversation

Raw and streaming generation share one token loop (`runtime/generation.rs`).
`GenerationOptions` sets the token budget and `SamplingOptions` sets
temperature, top-k, top-p and seed. Greedy selection keeps an exact lower-ID
tie policy. Sampled selection applies max-shifted weights, top-k then nucleus
filtering, and a deterministic per-request PRNG on both CPU and GPU. An
optional `JsonConstraint` masks logits according to a compiled JSON Schema
grammar (`prompt/grammar/`).

`Model::conversation` builds a conversation over a fixed-capacity `Session`
with the model's verified chat template (`prompt/template/`). Multi-turn
conversations reuse cached KV state when the prefix matches, and rewind or
replay cleanly when the framing changes, for example when reasoning history is
reframed. The synchronous conversation API and the server scheduler advance
the same cooperative turn state machine.

`GenerationEvent` exposes phase and token boundaries, and `StreamEvent` emits
complete UTF-8 chunks whose concatenation equals the final decoded text.
Rejected input or sampling settings leave committed state unchanged. An error
during evaluation or streaming invalidates the live conversation until it is
reset explicitly.

## Service

`crates/control` reads [settings](CONTROL.md), manages credentials and
persists catalog changes. Only an explicit `models pull` invokes the system
curl, for HTTPS; the engine provides SHA-256 verification. `crates/server`
owns HTTP framing, authentication, admission and a single registry for zero or
more named models. The default listener is IPv4 loopback; a private LAN
listener requires an inference credential, and a distinct token protects
administration, metrics and detailed health. Chat Completions, Responses and
Messages share one scheduler. Each resident model has its own RAM prefix cache
and disk namespace, and clients resend history on every request.

The scheduler admits requests under one active limit. A pinned future owns a
model handle and every turn borrowing that model. A single owner polls one
ready group at a time in round-robin order, so no model-specific compute
threads or unsafe lifetime extensions are needed. Releasing a group makes its
model eligible for LRU eviction or idle expiry.

## Numerical policy

Inference exposes two explicit compute profiles (`ComputeProfile`).

**`balanced` (default)** uses fast arithmetic calibrated against
full-vocabulary references on supported models.

- On CUDA (`CudaCompute::Balanced`), dense and routed projections use
  single-pass `Q8_1` INT8 Tensor-Core MMA (`mmq_*`), `dp4a` GEMV, BF16/TF32
  Tensor-Core MMA, F32-activation grouped MoE for IQ and offloaded experts,
  F16 Tensor-Core attention with F16 or `Q4_0` paged KV, and chunked WY
  DeltaNet. Routers, hyper-connections and Qwen4 DeltaNet state keep F32
  precision.
- On CPU (`CpuKernel::AvxVnni`), `Q8_0` projections and offloaded host-RAM MoE
  layers (`Q8_0`, `Q4_K`, `IQ4_XS`, `IQ3_S`, `IQ3_XXS`) use single-pass
  AVX-VNNI (`dpbusd`) with SIMD elementwise operations.

**`strict`** is the explicit verification and reference profile, with F32
activations and KV state.

- On CPU, `Scalar` is the correctness oracle, and `Avx2Packed` preserves the
  exact scalar accumulation order in serial and multicore execution.
- On CUDA, `F32` keeps F32 projection inputs (with compensated Tensor-Core
  arithmetic and F32 residual correction for batches), F32 KV caches and F32
  recurrent state.

On CPU, the settings loader selects AVX-VNNI for `balanced` when the processor
supports it and scalar otherwise; `strict` defaults to scalar, and an explicit
`kernel` overrides both. A CUDA device requires a CUDA build and compatible
hardware; CUDA never falls back to a CPU kernel. Cache identity includes
arithmetic placement wherever moving expert computation between devices
changes logits.

## Build

The CUDA build compiles the device sources in `crates/engine/src/cuda/kernels/`
to PTX with Clang's NVPTX backend, producing a strict module and a fast-math
module, and loads them through the system CUDA driver. CPU-only builds need
neither the driver nor a device compiler. External inference runtimes may be
used as independent verification references, never as hidden native
dependencies.

## Design rules

- Keep unsupported configurations explicit and validate artifacts before
  execution.
- Measure populated context separately from configured capacity.
- Check numerics before optimizing.
- No client owns a second model execution implementation.
