# Architecture

Inference is a local-first native engine. Its implementation is deliberately
small: add a component when it has a concrete responsibility, and keep the
same execution core across models, devices, and clients.

## Source layout

| Area | Responsibility |
|---|---|
| `crates/core/src/gguf.rs` | Bounded GGUF v3 catalog, metadata and tensor loading. |
| `crates/core/src/tokenizer/` | Byte BPE and architecture-specific pre-tokenization. |
| `crates/core/src/chat_template.rs` | Verified model-specific text framing and control IDs. |
| `crates/core/src/cpu/` | Scalar and packed numerical kernels, persistent compute team and CPU affinity. |
| `crates/core/src/ops.rs`, `ops/` | Shared device operation semantics, shapes and independent-sequence storage. |
| `crates/core/src/cuda/` | Native driver binding, device memory, kernel dispatch and original CUDA C++ operations. |
| `crates/core/src/lfm3.rs`, `lfm3/` | Architecture validation, tensor binding and forward execution. |
| `crates/core/src/mellum.rs`, `mellum/` | Routed expert layers, local and global attention, checkpoint-specific rotary parameters and device placement. |
| `crates/core/src/runtime.rs`, `runtime/` | Model dispatch, checked sessions, sequence state and decode cohorts. |
| `crates/core/src/generation.rs` | Shared greedy/sampled token generation and streaming events. |
| `crates/core/src/sampling.rs`, `stream.rs` | Seeded sampling and incremental UTF-8 decoding. |
| `crates/core/src/conversation.rs`, `conversation/` | Persistent conversations, exact transcript IDs and resumable turns. |
| `crates/wire/` | Bounded JSON parsing and loopback HTTP/SSE transport; JSON shared with the reference benchmark. |
| `crates/cli/` | Local command-line client and service adapter over the core. |
| `crates/cli/src/server/` | Request validation, bounded admission and scheduling, Responses and native session contracts. |
| `crates/core/examples/` | Reproducible benchmarks and trained-checkpoint verification. |

The workspace uses Rust's standard library and original implementations.
Neither the core nor the wire boundary depends on the CLI or an external
runtime. There is no third-party inference engine in the native execution path.

## Execution

A model opens a local artifact, validates the container and architecture,
and binds the associated tokenizer, optional verified chat profile and
weight tensors. Each session shares immutable weights and owns its position,
scratch allocations, and layer state. Prefill consumes a token sequence;
decode advances it by one token. Generation selects from the resulting logits.

LFM3 combines gated short convolutions, grouped-query global or sliding
attention, and a gated feed-forward path using shared device operations.
See [Models](MODELS.md) for the verified configuration.

The LFM3 layer recipe is statically dispatched over the device operation
contract. A one-token decode, a causal prefill tile, and an independent
decode cohort use that recipe with different row and state semantics. The
CPU adapter preserves the selected projection kernel. CUDA owns weights,
activation scratch, convolution history, F32 KV, rotary coefficients and
logit computation and deterministic greedy selection on the selected device.
Token IDs, validated model framing/metadata, session control and requested
full logits cross the host boundary. Greedy selection remains on-device;
probabilistic sampling reads full logits into the shared host sampler. The
model's forward computation does not change placement. A device or
evaluation error is explicit; a session whose state may have been partially
advanced is invalid.

The packed CPU backend can own a persistent team of compute threads,
configured by `CpuConfig`. Its thread budget includes the calling thread.
One evaluation acquires the team; independent output-row groups of a
projection use the same in-row accumulation order as the serial kernel.
Workers reuse private scratch and read a single prepared input panel.
At longer contexts, independent attention heads and token/head pairs may
also use the team after the causal tile's KV entries have been staged.
Each query still attends only to its permitted history. Small operations
remain serial. Optional affinity maps the caller and each worker to distinct
logical CPUs; it does not infer a heterogeneous processor's topology.
CUDA can capture the same single-token recipe as a device graph. The Q16
profile also reuses a captured prefill recipe when a whole-tile shape
repeats; its first evaluation runs directly. Sequence position and token
IDs are uploaded separately as control data, so replay advances the current
session rather than replaying fixed tokens or cached results. Weight
matrices use bounded immutable arenas; captures use session-owned activation
encoding storage and are released before their scratch addresses change.
One idle workspace may be recycled at the same capacity: convolution
history is zeroed and KV positions become visible only after being
overwritten. Other live sessions own distinct allocations. Profiling
executes direct launches.

CUDA decode cohorts use independent rows from two to eight live sessions
on the same loaded model. The shared projection kernels reuse weight
fragments across these rows; convolution, rotary position, causal
attention and KV writes use per-lane controls and state. The separate
cohort graph and scratch are cached lazily by lane count and maximum
capacity. Layer-state pointers and token IDs/positions are refreshed for
each evaluation; captured kernels reference the control buffers, not a
particular session's state. A one-lane cohort takes the original
single-sequence path. Cohort logits and greedy IDs are read per lane;
sampling remains per request. Cross-request prefill fusion is not part of
this execution path.

Packed LFM3 CPU decode can likewise evaluate two independent sessions in
one layer recipe. Its packed projections share weight reads across both
rows; convolution history, rotary position, attention and KV state remain
owned by each session. The cohort charges two vocabulary score buffers
to the shared reservation. Single-lane decode is unchanged. Scalar CPU
and target-only Mellum CPU do not use this cohort.

CUDA global attention supports the bounded longer context through a larger
score-buffer kernel and a block-wide merge of 64-token partials. Short
capacities retain the original short-score and single-warp merge paths.
Kernel selection depends on the cache capacity, not the current position,
so repeated graph shapes remain valid as populated context grows. Sliding
attention retains its bounded ring; global KV grows with capacity.

## Generation and conversation

The raw and streaming paths use one token generation loop. `GenerationOptions`
defines the per-request token budget and `SamplingOptions` defines temperature,
top-k, top-p and seed. Greedy selection retains the exact lower-ID tie policy;
sampled selection applies stable score ordering, max-shifted weights, top-k
then nucleus filtering and a deterministic per-request random sequence.
Identical logits and settings establish reproducibility; approximate compute
profiles need not produce identical sampled outputs across backends.

`Model::conversation` creates a conversation on a fixed-capacity `Session`
using the recognized model-specific text template. LFM3 appends the new user
turn and assistant prefix to its retained IDs. Mellum renders the conversation
again when a new user turn changes how the template represents prior reasoning.
The session can rewind to the common prefix if the sliding cache still holds
every key required by its next query. Otherwise the engine rebuilds the state.
The session commits the emitted IDs, including the final ID on a length stop,
and one canonical closing frame. A fresh replay of those IDs is the
correctness oracle for cached turns.

A conversation turn can be advanced through bounded prefill, single-token
decode, and closing-frame commit steps. The synchronous conversation API
and the service scheduler advance the same state machine.
`Model::decode_batch` checks ownership, positions, capacities and token IDs
before evaluating independent sessions. `Model::decode_turn_batch` advances
ready conversations while retaining their own sampling and streaming state.
An uncertain device evaluation invalidates every affected lane; an observer
or sampling failure after successful evaluation invalidates its own lane.

The input, requested output and closing frame must fit before evaluation.
Unexpected generated non-text IDs fail in plain chat; raw continuation keeps
its decoding policy.
Rejected input or sampling settings do not mutate the committed state. A
device or streaming callback error invalidates the live conversation; an
explicit reset discards its transcript but retains the loaded weights and
system message. There is no silent history truncation or on-disk persistence.

`GenerationEvent` exposes phase/ID boundaries, and `StreamEvent` also emits
only complete UTF-8 chunks. The chunk concatenation matches the final decoded
text, including the raw decoder's replacement policy for invalid bytes.
`Generation` reports new input tokens, generated IDs, text, and stop reason.
The library exposes these contracts, `Conversation`, `Model`, `Session`,
`Tokenizer`, `Device`, `CpuKernel`, `CpuConfig`, and independent decode
steps; the CLI remains a thin client.

## Local service

The service binds to IPv4 loopback and owns a single loaded `Model` for its
lifetime. The request adapter validates the bounded HTTP/JSON contract before
using the same conversation and generation implementation as the CLI. SSE
starts at the generation loop's prefill notification, after context and
sampling validation. A terminal success event follows the committed closing
frame, not merely the last streamed text chunk.

Transient Responses requests supply complete plain-text history. A fresh
conversation frames earlier user/assistant pairs and their closing controls
in the recognized template, then evaluates the entire prefix in a single
generation request. Text supplied by a client is encoded as text; it is not
assumed to reproduce the original sampled token segmentation. Explicit native
sessions instead retain exact engine-owned token IDs and reuse incremental KV
state. By default, the service retains at most two conversations and
processes one connection at a time. Concurrent mode is explicit. One
compute owner admits bounded work, alternates ready decode with a bounded
prefill quantum, and completes closing frames before successful terminal
delivery. Multiple ready CUDA decode lanes or two packed LFM3 CPU lanes
can run as a real cohort. Other CPU profiles share one compute team and
advance cooperatively.
There is no deliberate batch-formation delay for a lone ready request.
Retained sessions permit only one active turn. Reset and release are
explicit; a failed generation or uncertain delivery invalidates retained
state.

Admission accounts for per-session state and scratch, shared decode
cohort workspaces, and an idle workspace reservation in addition to the one loaded
model. It enforces configured active, retained, queued and workspace bounds,
and checks current host/device memory headroom before allocating another
workspace. Independent, bounded I/O workers and per-connection frame queues
keep socket reads and writes off the compute owner. Overload, response
backpressure, expiry and disconnection are failure paths, not implicit
placement or precision changes.

The wire boundary has bounded reads and writes, no external dependencies, and
no access to model placement or weights. The adapter never implements model
forward execution. See [Local API](API.md) for the exact supported subset.

## Numerical policy

F32 activations and state are the reference. F32 and Q8_0 weight matrices
use validated shapes and explicit encodings; Q8_0 projections operate on
quantized weights. The scalar backend is the correctness oracle.

CPU kernel selection is explicit and checked against processor capabilities.
The packed AVX2 LFM3 path keeps scalar accumulation order in serial and
multicore execution. Other accelerated
selectors remain available for evaluation, including an approximate
activation path using AVX-VNNI. They are not silently selected as the default.

CUDA stores the original Q8_0 coefficients and half-scale bits in a
tile-oriented layout, without weight precision conversion or persistent
duplicate weight storage. The default F32 profile retains the original F32
projection inputs, including
compensated tensor-core arithmetic with F32 residual correction for batches.
The explicit `q16` profile encodes each 32-value projection input block
using its F32 maximum magnitude divided by 32,639, nearest-even rounding
into a signed fixed-point value, and two balanced signed INT8 digit
planes. The integer dot reconstructs both planes in I32; scaling,
accumulation, normalization, attention, convolution, KV and logits use
F32. Blocks outside the supported encoding range use their original F32
inputs in a GPU correction path. No CPU numerical fallback is used.
Reduction order can differ from the scalar oracle; the strict and opt-in
profiles have separate trained-checkpoint full-logit and exact-ID gates,
alongside synthetic operation and session tests.

## Extension boundaries

Future device and model support will follow these responsibilities, rather
than duplicating the complete runtime for every architecture:

| Boundary | Responsibility |
|---|---|
| Numerical operations | Shapes, numerical types, quantization, and operation semantics. |
| Devices | Native memory, transfers, compute, synchronization, capabilities, and accounting. |
| Architecture | Model-specific computation and state, expressed through shared operations. |
| Runtime | Sessions, placement, execution, context management, and generation. |
| Profiles | Verified model/device capabilities and measured tuning choices. |
| Evaluation | Deterministic oracles, quality checks, and repeatable performance workloads. |
| Clients | CLI and local service interfaces sharing the core. |

The optional `cuda` build compiles the original CUDA C++ device program to
PTX with Clang's NVPTX backend and loads it through the system CUDA driver.
No CUDA runtime inference library or CPU placement fallback is used. Device
execution is enabled explicitly and limited to the implemented LFM3 profile
and compute capability 12.0. CPU-only builds require neither the CUDA driver
nor a device compiler. External inference programs may be used as independent
verification tools, never as hidden native dependencies.

Keep unsupported configurations explicit, validate artifacts before execution,
and measure populated context separately from configured capacity. Numerical
checks precede optimizations. No client should own a second model execution
implementation.
