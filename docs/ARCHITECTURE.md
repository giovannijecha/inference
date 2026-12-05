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
| `crates/core/src/cpu/` | Scalar numerical primitives, quantized projection kernels, attention and causal convolution. |
| `crates/core/src/ops.rs` | Shared device operation semantics, shapes and associated storage. |
| `crates/core/src/cuda/` | Native driver binding, device memory, kernel dispatch and original CUDA C++ operations. |
| `crates/core/src/lfm3.rs`, `lfm3/` | Architecture validation, tensor binding and forward execution. |
| `crates/core/src/runtime.rs` | Model dispatch, checked sessions and sequence state. |
| `crates/core/src/generation.rs` | Shared greedy/sampled token generation and streaming events. |
| `crates/core/src/sampling.rs`, `stream.rs` | Seeded sampling and incremental UTF-8 decoding. |
| `crates/core/src/conversation.rs` | Persistent conversation, exact transcript IDs and context accounting. |
| `crates/wire/` | Bounded JSON parsing and loopback HTTP/SSE transport; JSON shared with the reference benchmark. |
| `crates/cli/` | Local command-line client and service adapter over the core. |
| `crates/cli/src/server/` | Request validation, Responses and native session contracts, retained conversations. |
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
contract; both a one-token decode and a causal prefill tile use that recipe.
The CPU adapter preserves the selected projection kernel. CUDA owns weights,
activation scratch, convolution history, F32 KV, rotary coefficients and
logit computation and deterministic greedy selection on the selected device.
Token IDs, validated model framing/metadata, session control and requested
full logits cross the host boundary. Greedy selection remains on-device;
probabilistic sampling reads full logits into the shared host sampler. The
model's forward computation does not change placement. A device or
evaluation error is explicit; a session whose state may have been partially
advanced is invalid.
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
using the recognized model-specific text template. It frames the first turn
with the optional system message and appends only the new user/assistant
prefix on later turns. All emitted IDs and the closing frame are evaluated
into the session before committing the exact transcript. The last emitted
ID on the output-limit path is retained too; a selected end token is not emitted
and the canonical closing frame is retained once. A fresh replay of those
same IDs is the correctness oracle for cached turns.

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
`Tokenizer`, `Device` and `CpuKernel`; the CLI remains a thin client.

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
state. The service owns at most two retained conversations, processes one
connection at a time, and invalidates a retained session if a generation or
its terminal delivery fails. Reset and release are explicit.

The wire boundary has bounded reads and writes, no external dependencies, and
no access to model placement or weights. The adapter never implements model
forward execution. See [Local API](API.md) for the exact supported subset.

## Numerical policy

F32 activations and state are the reference. F32 and Q8_0 weight matrices
use validated shapes and explicit encodings; Q8_0 projections operate on
quantized weights. The scalar backend is the correctness oracle.

CPU kernel selection is explicit and checked against processor capabilities.
The packed AVX2 LFM3 path keeps scalar accumulation order. Other accelerated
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
