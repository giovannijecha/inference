# Architecture

Inference is a local-first native engine. Its implementation is deliberately
small: add a component when it has a concrete responsibility, and keep the
same execution core across models, devices, and clients.

## Source layout

| Area | Responsibility |
|---|---|
| `crates/core/src/gguf.rs` | Bounded GGUF v3 catalog, metadata and tensor loading. |
| `crates/core/src/tokenizer/` | Byte BPE and architecture-specific pre-tokenizers. |
| `crates/core/src/cpu/` | Scalar numerical primitives, quantized projection kernels, attention and causal convolution. |
| `crates/core/src/qwen3.rs`, `lfm3.rs` | Architecture validation, tensor binding and forward execution. |
| `crates/core/src/runtime.rs` | Model dispatch, sessions, context state and generation. |
| `crates/cli/` | Local command-line client. |
| `crates/core/examples/` | Reproducible benchmarks and trained-checkpoint verification. |

The core uses Rust's standard library and original implementations. The CLI
depends only on the core. There is no third-party inference engine in the
native execution path.

## Execution

A model opens a local artifact, validates the container and architecture,
and binds the associated tokenizer and weight tensors. Each session shares
immutable weights and owns its positions, scratch allocations, and layer
state. Prefill consumes a token sequence; decode advances the session by
one token. Greedy generation uses the resulting logits.

Qwen3 uses grouped-query attention and a dense feed-forward path. LFM3
shares the applicable primitives and adds gated short convolutions and
layer-specific global or sliding attention. See [Models](MODELS.md) for
the verified configurations.

The library exposes `Model`, `Session`, `Tokenizer`, `CpuKernel`,
`Generation`, and `GenerationEvent` through its public API. The CLI uses
these contracts rather than implementing a separate inference path.

## Numerical policy

F32 activations and state are the reference. F32 and Q8_0 weight matrices
use validated shapes and explicit encodings; Q8_0 projections operate on
quantized weights. The scalar backend is the correctness oracle.

CPU kernel selection is explicit and checked against processor capabilities.
The packed AVX2 LFM3 path keeps scalar accumulation order. Other accelerated
selectors remain available for evaluation, including an approximate
activation path using AVX-VNNI. They are not silently selected as the default.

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
| Clients | CLI and future service interfaces sharing the core. |

The present implementation is CPU-only. Native accelerator support, beginning
with CUDA, is a planned extension, not an existing backend. Platform drivers
and hardware APIs belong at the device boundary; external inference programs
may be used as independent verification tools, never as hidden native
dependencies.

Keep unsupported configurations explicit, validate artifacts before execution,
and measure populated context separately from configured capacity. Numerical
checks precede optimizations. No client should own a second model execution
implementation.
