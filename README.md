# Inference

An original native engine for running language models locally.

Inference combines a lean Rust core with explicit model architecture adapters,
native x86-64 CPU and NVIDIA CUDA compute kernels, persistent execution
sessions, block-paged KV caches, persistent SSD prefix caching, and
reproducible evaluation. The engine runs independently of other inference
runtimes and has zero external Rust dependencies.

## Status

`0.1.0` is a **source-only development release** targeting four model
architectures; no prebuilt binaries, installers, model weights, or GUI
deliverables are distributed. Verified build and test environments are native
Windows x86-64 (Rust GNU/LLVM toolchain; MSVC is unverified) and Ubuntu Linux
under WSL2 (bare-metal Linux is unverified). Coverage varies by model and
separates architectural capacity from verified real-checkpoint workloads.

- **LFM3-1.7B (`Q8_0`)**: fixed regression baseline (gated short convolutions +
  global/sliding GQA) on CPU (`Scalar`, `Avx2Packed`, `AvxVnni`) and CUDA
  (`strict` / `balanced`), verified on both Windows GNU/LLVM and Ubuntu WSL.
- **Nanbeige4.3-3B (`Q4_K_M`, `Q8_0`, `BF16`)**: looped dense GQA (44 logical
  layers from 22 physical layers, SentencePiece tokenizer, GGUF and Safetensors)
  with Radix and SSD prefix caching, continuous batching capacity up to `C = 16`,
  and adaptive n-gram speculation (0.1.0 real-checkpoint CUDA checks on Ubuntu
  WSL2, 12 GiB VRAM, observed `BF16 strict` at `C = 1` and `Q4_K_M balanced` at
  `C = 1`, `C = 2`, and `C = 4`; earlier `Q8_0` and `C = 16` runs are
  historical pre-0.1.0 records).
- **Inkling 2 Mini (`NVFP4`)**: looped routed MoE (`26B/5.4B`, 128 experts
  top-8, 48 logical layers from 24 physical layers, `o200k` tokenizer, Block
  AttnRes, static/dynamic causal short convolutions, relative-bias sliding +
  global attention, beyond-VRAM execution-weighted MoE LRU cache, and
  `F16`/`Q8_0`/`Q4_0` paged KV capacity; 0.1.0 real-checkpoint CUDA checks on
  Ubuntu WSL2, 12 GiB VRAM, observed `C = 1` at `context = 4608` in both
  `balanced F16` and `strict F32`).
- **Qwen4-35B-A3B (`UD-IQ3_XXS`)**: beyond-memory sparse hybrid MoE (`35B+PLE /
  3.8B`, 256 experts top-8, Hyper-Connections, lazy disk-backed PLE, Gated
  DeltaNet, Lightning sparse-indexer gated GQA, tiered `Vram`/`PinnedHost`/`SsdBacked`
  KV capacity up to native `1,048,576` context, and opt-in native `blk.40` MTP
  speculation). **Windows support is experimental in 0.1.0 and is not qualified
  for dependable unattended use.** On CUDA `balanced`, omitting speculation
  options defaults to target-only `off` (opt-in MTP is available via library
  options and `inference-tools`, with no `inference serve` opt-in in 0.1.0 and
  no claim of cross-route greedy equivalence, sampling equivalence, or
  comparative speed). Earlier pre-0.1.0 Windows runs on one 12 GiB VRAM /
  32 GiB RAM workstation with `UD-IQ3_XXS` mixed weights exercised `1,048,576`
  configured capacity against `1,024,052` actual input IDs and recovered three
  requested codes (see
  [Performance](docs/PERFORMANCE.md#restored-context-and-correctness)); that
  historical record does not qualify every token position, other weight
  quantizations, general task quality, other platforms, or current-release
  timing. Real-hardware 0.1.0 Windows checks for explicit `Off` SSD restore and
  paired seeded control, explicit `Mtp` depth-2 SSD isolation and positive
  drafting, and authenticated loaded `/health?detail=1` in the service remain
  unverified in 0.1.0 and are deferred to `0.1.x`.

The default compute profile is `balanced`. Use `strict` for F32 verification
on supported configurations. One model registry serves Chat Completions (documented
text/JSON-Schema/client-tool subset), stateless text-only Responses, and Messages
(documented text/client-tool subset), including streaming. The service binds to
loopback by default. Administration requires a separate token. LAN access is
opt-in, authenticated and **unencrypted HTTP** (configuration is verified on
loopback; physical multi-host LAN deployment is unverified). Use it only on a
trusted network.

See [Models](docs/MODELS.md), [Architecture](docs/ARCHITECTURE.md),
[Local API](docs/API.md), and [Performance](docs/PERFORMANCE.md).

## Quick start

Install [Rust](https://www.rust-lang.org/tools/install) 1.95 or newer and a
working native linker (on Windows, verified with Rust GNU/LLVM
`x86_64-pc-windows-gnullvm` and Clang; MSVC is unverified). The CPU-only build
requires neither Clang's NVPTX target nor a CUDA driver. Clone the repository
and build the CLI:

```sh
git clone https://github.com/giovannijecha/inference.git
cd inference
cargo build --release --locked --offline -p inference-control
```

Initialize the service from the repository root. Add the `.exe` suffix on
Windows. No model or numeric resource limits are required at startup.

```sh
target/release/inference config init
target/release/inference config check
target/release/inference serve
```

Check readiness at `http://127.0.0.1:8080/health`. Place a verified
[LFM3 checkpoint](docs/MODELS.md) at `weights/model.gguf` relative to the
settings file. In another terminal, register it and inspect the running service.

```sh
target/release/inference models add local model.gguf --context 4096
target/release/inference models load local
target/release/inference status --model local --json
```

See [Control](docs/CONTROL.md) for settings locations, administrator tokens,
model downloads, cache management and Linux user services. Only the optional
`models pull` command requires system curl (verified offline with mock
transports; live HTTPS pulls are unverified in 0.1.0). Inference verifies each
SHA-256. Staged private binary execution is verified on Windows GNU/LLVM and
Ubuntu WSL; system-wide installation and live Linux `systemd` activation are
unverified. See the [API](docs/API.md) for client requests and the
[development tools](tools/README.md) for raw generation and benchmarks.

### Native CUDA

Build with Clang 22 and its NVPTX target available (`INFERENCE_CUDA_CLANG`
can select the device compiler). A CUDA driver supporting PTX 8.7 and a
compute capability 12.0 device are required. The CPU-only build requires
neither. Stop the service before replacing the executable.

```sh
cargo build --release --locked --offline -p inference-control --features cuda
```

Set `"device": "cuda:0"` in the settings file, check it and restart
`inference serve`. The planner chooses memory and concurrency limits from
the available hardware. Optional settings can lower them.

## Design

- One shared engine, with explicit architecture and device boundaries.
- Checked model loading, untrusted-input validation, and session-owned state.
- Scalar CPU reference operations and independently verified acceleration.
- One HTTP/SSE service with a loopback default over `inference-engine`, configured by `inference-control`.
- Native Windows and Linux design targets (0.1.0 verified on native Windows GNU/LLVM and Ubuntu WSL2).

See [Architecture](docs/ARCHITECTURE.md).

## Verification and performance

The workspace includes self-contained correctness tests, trained-checkpoint
verifiers, and fixed-workload benchmarks. Offline CPU verification requires no
model downloads, no CUDA device compiler, and no NVIDIA GPU:

```sh
cargo fmt --all -- --check
cargo check --locked --offline --workspace --all-targets
cargo clippy --locked --offline --workspace --all-targets -- -D warnings
cargo test --locked --offline --workspace --all-targets
```

With Clang 22 NVPTX available (`INFERENCE_CUDA_CLANG` if needed), CUDA feature
compilation and non-GPU workspace tests also run without opening a physical GPU
at runtime:

```sh
cargo clippy --locked --offline --workspace --all-targets --all-features -- -D warnings
cargo test --locked --offline --workspace --all-targets --all-features
```

Run the opt-in synthetic CUDA device suite serially on an NVIDIA GPU (excluding
real-checkpoint and Linux ext4 filesystem checks):

```sh
cargo test --release --locked --offline -p inference-engine --features cuda --lib -- --ignored --test-threads=1 --skip real_ --skip pinned_ --skip trained_ --skip packed_to_single --skip file_hash_linux_tests --skip linux_mincore --skip linux_page_cache
cargo test --release --locked --offline -p inference-engine --features cuda --test execution -- --ignored --test-threads=1
```

On Linux, page-cache eviction tests require a disk-backed ext4 `TMPDIR` (not
`tmpfs`):

```sh
TMPDIR=/path/to/private/ext4/tmp cargo test --locked --offline -p inference-engine --lib runtime::file_hash_linux_tests -- --ignored --test-threads=1
TMPDIR=/path/to/private/ext4/tmp cargo test --release --locked --offline -p inference-engine --features cuda --lib format::gguf::cache_tests::linux_mincore -- --ignored --test-threads=1
TMPDIR=/path/to/private/ext4/tmp cargo test --release --locked --offline -p inference-engine --features cuda --lib cuda::moe::load_ram::tests::linux_page_cache -- --ignored --test-threads=1
```

See [Performance](docs/PERFORMANCE.md) for historical benchmark records and
explicit scope notes.

## Current limits

Compatibility is restricted to the verified architectures, container formats
(GGUF v3 single/split and HuggingFace Safetensors), and tensor encodings
documented in [Models](docs/MODELS.md). Multimodal inputs, arbitrary Jinja
template execution, and multi-GPU tensor parallelism are not implemented;
unsupported artifacts and options fail explicitly.

- **Direct shared-model CUDA concurrency:** `inference-server` serializes model
  compute through a single scheduler owner. Direct Rust library callers sharing
  one `Arc<Model>` on CUDA must serialize CUDA calls across sessions in 0.1.0.
- **Linux/WSL idle RSS retention:** Under repeated model loading and unloading
  within one process, idle host RSS can remain elevated or grow across switches
  even after models unload; sustained multi-model switching and long-lived
  service stability are not yet qualified.
- **Persistent SSD near-tail threshold:** Automatic periodic and near-tail SSD
  prefix checkpoint planning is enabled only for aligned `save_boundary >= 4,096`
  tokens (`prompt.len() >= 4,097`); below `4,096`, retained aligned prefixes,
  available RAM Radix entries, older disk prefixes, and caller prefix hints can
  still be reused when leading aligned blocks match (see [API](docs/API.md) and
  [Architecture](docs/ARCHITECTURE.md)).
- **Experimental Windows Qwen4 status in 0.1.0:** The Qwen4 adapter is
  retained in 0.1.0, but Windows Qwen4 execution is experimental and is not
  qualified for dependable unattended use. Loading the beyond-memory split
  checkpoint can encounter host memory pressure on a 32 GiB RAM workstation;
  do not assume other platforms or configurations are covered by implication.
  Three real-hardware 0.1.0 Windows checks remain unverified and are deferred
  to `0.1.x`: explicit `Off` SSD restore with paired seeded control, explicit
  `Mtp` depth-2 SSD isolation with positive drafting, and authenticated loaded
  `/health?detail=1` in `inference serve`.
- **Unverified environments, packaging, and operations:** Prebuilt binaries,
  installers, and GUI deliverables are not provided in 0.1.0. Bare-metal Linux,
  Windows MSVC, system-wide installation, live Linux `systemd` activation, live
  HTTPS `models pull`, and physical multi-host LAN are not yet verified.

## License

The original engine is licensed under [MIT](LICENSE). Derived Unicode category
data retains its [separate license notice](crates/engine/src/tokenizer/unicode_generated.rs).
Model weights are not distributed with the engine and have their own licenses.
