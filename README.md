# Inference

An original native engine for running language models locally.

Inference combines a small Rust core with explicit model architectures, native
compute kernels, and reproducible evaluation. The engine runs independently
of other inference runtimes and has no external Rust dependencies.

## Status

Early development. The engine currently supports native inference
and deterministic text generation with two verified GGUF checkpoints:

| Model | Weights | Execution |
|---|---|---|
| [LFM3-1.7B](docs/MODELS.md#lfm3-17b) | Q8_0 | Scalar, accelerated AVX2, native CUDA |
| [Qwen3-0.6B](docs/MODELS.md#qwen3-06b) | Q8_0 | Scalar |

Both CPU checkpoints and the LFM3 CUDA profiles have been verified on
Windows x86-64 and in native Linux x86-64 executables under WSL, on compute
capability 12.0 for CUDA. The WSL check used PTX generated through the
local Windows Clang NVPTX compiler. Compatibility is specific to the
documented artifacts and configurations, not every model packaged in GGUF.

## Quick start

Install [Rust](https://www.rust-lang.org/tools/install) 1.95 or newer and a
working native linker. Clone the repository and build the workspace:

```sh
git clone https://github.com/giovannijecha/inference.git
cd inference
cargo build --release --locked --offline --workspace
```

Download a verified checkpoint from [Models](docs/MODELS.md) and keep it
outside the source tree. For example, with Qwen3-0.6B Q8_0:

```sh
cargo run --release --locked --offline -p inference-cli -- tokenize "/path/to/Qwen3-0.6B-Q8_0.gguf" "The capital of France is"
cargo run --release --locked --offline -p inference-cli -- run "/path/to/Qwen3-0.6B-Q8_0.gguf" "The capital of France is" --max-new-tokens 8 --context 128
```

The tokenizer returns `[785, 6722, 315, 9625, 374]`. The current CLI performs
raw greedy continuation and writes only the generated text, including its
leading space. It does not apply a chat template or download weights.

For LFM3, select `--kernel avx2-packed` on x86-64 processors with AVX2 and
F16C to use the verified packed CPU path. The portable scalar path is the
default. Run the CLI with `--help` for the available options.

For native LFM3 CUDA execution, build with Clang 22 and its NVPTX target
available (`INFERENCE_CUDA_CLANG` can select the device compiler). A CUDA
driver supporting PTX 8.7 and a compute capability 12.0 device are required.
The CPU-only build does not require either. CUDA placement is explicit:

```sh
cargo run --release --locked --offline -p inference-cli --features cuda -- run "/path/to/LFM3-1.7B-Q8_0.gguf" "The capital of Italy is" --device cuda --max-new-tokens 8 --context 128
```

CUDA defaults to the strict F32 activation profile. Select
`--cuda-compute q16` explicitly for the measured, block-scaled 16-bit
fixed-point projection profile. Both profiles keep the original Q8_0
weights and F32 sequence state and logits; exceptional Q16 blocks are
evaluated using their original F32 inputs on the GPU. There is no implicit
CPU placement fallback.

## Design

- One shared engine, with model-specific architecture adapters.
- Explicit numerical formats, checked model loading, and session-owned state.
- Scalar reference operations and independently verified acceleration.
- Native Windows and Linux as first-class platform targets.
- A small command-line client over the reusable library.

See [Architecture](docs/ARCHITECTURE.md) for the current implementation and
the boundaries for future device backends.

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

For an enabled CUDA build, the explicit device tests run with
`cargo test --release --locked --offline --workspace --features cuda -- --ignored --test-threads=1`.

[Performance](docs/PERFORMANCE.md) documents reproducible measurements,
including the exact workload, prefill latency, decode throughput, memory,
and numerical checks. Results are scoped to the measured configuration.

## Current limits

Text-only, greedy generation; single-file GGUF v3 with supported architectures
and tensor encodings; at most 1,024 session tokens, subject to the checkpoint
and memory budget. Chat interfaces, serving, additional formats,
long-context execution beyond this limit, and multimodal support are not yet
implemented.

## License

The original engine is licensed under [MIT](LICENSE). Derived Unicode category
data retains its [separate license notice](crates/core/src/tokenizer/unicode.rs).
Model weights are not distributed with the engine and have their own licenses.
