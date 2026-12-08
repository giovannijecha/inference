# Inference

An original native engine for running language models locally.

Inference combines a small Rust core with explicit model architectures, native
compute kernels, persistent execution sessions, and reproducible evaluation.
The engine runs independently of other inference runtimes and has no external
Rust dependencies.

## Status

Early development. LFM3-1.7B Q8_0 runs on scalar and accelerated x86-64
CPU kernels and native NVIDIA CUDA kernels. The engine provides raw text
continuation and a shared, stateful text generation runtime, including plain
multi-turn chat, streaming, and seeded sampling. A loopback HTTP service
exposes a text-only Responses API subset and native retained sessions.
The packed CPU backend supports an explicit persistent compute team and
two-lane LFM3 decode cohorts. CUDA also supports independent-sequence
decode cohorts, and the service can schedule concurrent requests with
bounded admission and memory.
[LFM3 model profile](docs/MODELS.md#lfm3-17b)

The shared engine also executes the routed-expert Mellum2.1 Thinking Q8_0
checkpoint. Short greedy traces matched across Windows and native Linux
under WSL. On both platforms the terminal, Responses API and retained-session API
also reproduced the same eight-token reasoning continuation with 16 CPU
layers and 12 CUDA layers. The model catalog records the exact artifact,
inputs and limits of these checks. [Mellum2.1 Thinking](docs/MODELS.md#mellum21-12b-a25b-thinking)

Compatibility is restricted to the documented artifacts and configurations,
not every model packaged in GGUF. The runtime and full populated 4,096-token
context checks passed on Windows x86-64 and native Linux under WSL.
At the preceding sealed 4,096-token regression checkpoint the scalability
verification passed 161 workspace tests on each platform,
including explicit native CUDA tests, and measured multicore execution,
independent decode cohorts and bounded concurrent service workloads.
The current source checkpoint passed 161 non-ignored workspace tests and
61 explicit CUDA operation tests on each platform, with no failures.
Trained-model diagnostics and measured configurations are reported separately.
The loopback API passed real text, streaming, session and error checks on
both platforms; an isolated Codex CLI 0.174.0 text-only client was verified on
Windows. See [Local API](docs/API.md) for the intentionally limited contract.
See [Models](docs/MODELS.md) and
[Performance](docs/PERFORMANCE.md) for verification scope.

## Quick start

Install [Rust](https://www.rust-lang.org/tools/install) 1.95 or newer and a
working native linker. Clone the repository and build the workspace:

```sh
git clone https://github.com/giovannijecha/inference.git
cd inference
cargo build --release --locked --offline --workspace
```

Download the verified checkpoint from [Models](docs/MODELS.md) and keep it
outside the source tree. For example:

```sh
cargo run --release --locked --offline -p inference-cli -- tokenize "/path/to/LFM3-1.7B-Q8_0.gguf" "La capitale d'Italia è"
cargo run --release --locked --offline -p inference-cli -- run "/path/to/LFM3-1.7B-Q8_0.gguf" "La capitale d'Italia è" --max-new-tokens 6 --context 128
```

The tokenizer returns `[2501, 36848, 277, 39211, 3292]`. The raw greedy
continuation is ` Roma. La città è situ`. `run` writes only the continuation,
including any leading space, without applying a chat template.

On x86-64 processors with AVX2 and F16C, select `--kernel avx2-packed` for
the accelerated LFM3 CPU path. The portable scalar path is the default.
For multicore packed execution, add `--threads N`; the caller is included
in the budget. Optional `--affinity CPU,...` supplies one distinct logical
CPU per compute thread. The best budget and affinity are hardware-dependent;
see the measured profiles in [Performance](docs/PERFORMANCE.md).

### Native CUDA

Build with Clang 22 and its NVPTX target available (`INFERENCE_CUDA_CLANG`
can select the device compiler). A CUDA driver supporting PTX 8.7 and a
compute capability 12.0 device are required. The CPU-only build requires
neither. CUDA placement is explicit:

```sh
cargo run --release --locked --offline -p inference-cli --features cuda -- run "/path/to/LFM3-1.7B-Q8_0.gguf" "The capital of Italy is" --device cuda --max-new-tokens 8 --context 128
```

CUDA defaults to the strict F32 activation profile. Select
`--cuda-compute q16` explicitly for the measured, block-scaled 16-bit
fixed-point projection profile. Both retain the original Q8_0 weights and
F32 sequence state and logits; exceptional Q16 blocks use their original
F32 inputs on the GPU. There is no implicit CPU placement fallback.

### Interactive chat

```sh
cargo run --release --locked --offline -p inference-cli --features cuda -- chat "/path/to/LFM3-1.7B-Q8_0.gguf" --device cuda --cuda-compute q16 --context 4096 --max-new-tokens 256
```

Use `--device cpu --kernel avx2-packed` instead for the corresponding CPU
path. The model is loaded once; each new message appends to the existing
conversation's KV cache and convolution history. The CLI reads one line
per turn and streams valid UTF-8. `/reset` clears the conversation without
reloading weights; `/exit` or end of input exits. `--system TEXT` supplies
an optional system message that remains in effect after reset.

The supported LFM3 template uses plain non-thinking text mode. The input,
requested output, and closing frame must fit the remaining context before
evaluation begins. History is never silently truncated and is not saved to
disk. If context runs out, reset explicitly or choose a larger supported
capacity for a new conversation.

Both `run` and `chat` accept `--temperature`, `--top-k`, `--top-p`, and
`--seed`. The defaults are greedy (`temperature=0`), no top-k or nucleus
filter, and seed 0. A positive temperature enables sampled generation. The
seed is initialized per request/turn; `top-k=0` and `top-p=1` disable their
respective filters, and `top-k=1` is equivalent to greedy selection.
Greedy generation retains device-side token selection
on CUDA; sampling uses the shared host sampler over full logits.

### Serve a local model

```sh
cargo run --release --locked --offline -p inference-cli --features cuda -- serve "/path/to/LFM3-1.7B-Q8_0.gguf" --device cuda --cuda-compute q16 --context 4096 --port 8080
```

The server loads one model and listens only on `127.0.0.1`. Applications can
send text requests to `/v1/responses` and receive JSON or server-sent events.
Explicit native sessions keep their token history and KV state between turns.
The default preserves serial serving. Use `--max-active 4 --max-batch 4
--max-retained 4` to opt into four active and retained slots and CUDA
decode cohorts of up to four lanes, subject to admission memory checks.
For LFM3 with `--kernel avx2-packed`, `--max-active 2 --max-batch 2`
enables two-lane packed CPU decode on one compute team. Other CPU model
profiles currently require `--max-batch 1`.
See [Local API](docs/API.md) for the supported contract, limitations and
client configuration.

## Design

- One shared engine, with explicit architecture and device boundaries.
- Checked model loading, numerical formats, and session-owned state.
- Scalar reference operations and independently verified acceleration.
- CLI and local service over the same generation and conversation runtime.
- Native Windows and Linux as first-class platform targets.

See [Architecture](docs/ARCHITECTURE.md) for the implementation and public
library contracts.

## Verification and performance

The workspace includes self-contained correctness tests, trained-checkpoint
verification tools, and a fixed-workload native benchmark. The tests create
their own small checkpoints; they do not need model downloads.

```sh
cargo fmt --all -- --check
cargo check --locked --offline --workspace --all-targets
cargo clippy --locked --offline --workspace --all-targets -- -D warnings
cargo test --locked --offline --workspace --all-targets
```

Run the CUDA operation tests on the selected NVIDIA device with
`cargo test --release --locked --offline -p inference-core --features cuda --lib cuda:: -- --ignored --skip pinned_q4_output_projection_isolates_single_matrix_error --skip pinned_q4_first_query_with_real_normalized_embeddings --test-threads=1`.
The two separate trained Q4 projection diagnostics read the checkpoint
selected by `INFERENCE_Q4_MODEL`; the first-query diagnostic also reads
the input IDs selected by `INFERENCE_ROUTE_MANIFEST`.
See [Performance](docs/PERFORMANCE.md) for deterministic regressions, context
and generation verification, and measured workloads.

## Current limits

The engine runs text inference and conversation from single-file GGUF v3
checkpoints with the documented tensor encodings and model profiles. Context capacity
depends on the architecture, placement and available KV memory. The LFM3
4,096-token regression and longer populated probes are described in the
model and performance documentation.
Other chat templates, multimodal inputs, tool calling, complete provider API
compatibility, multi-GPU placement, and fused cross-request prefill are
not implemented. Independent-sequence decode batching is available for
the documented LFM3 packed CPU and CUDA profiles and the Mellum target-only
CUDA and packed mixed-placement profiles.

## License

The original engine is licensed under [MIT](LICENSE). Derived Unicode category
data retains its [separate license notice](crates/core/src/tokenizer/unicode.rs).
Model weights are not distributed with the engine and have their own licenses.
