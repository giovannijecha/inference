# Inference

Run a local language model from Rust or serve it over HTTP. Inference reads [supported checkpoints](#models) directly and runs them with its own x86-64 CPU and NVIDIA CUDA kernels. The CLI and the server share one Rust engine with no third-party crate dependencies.

The server implements subsets of [Chat Completions and Responses](docs/API.md) and [Anthropic Messages](docs/MESSAGES.md). It can reuse a prompt prefix from memory or restore it from an SSD after a restart.

Version 0.1.0 is a source-only pre-release. It ships no model weights, prebuilt binaries, installers or GUI.

## Quick start

Serve LFM3-1.7B on the CPU and send it a chat message. No GPU or CUDA compiler is needed.

- Install Git, [Rust](https://www.rust-lang.org/tools/install) 1.95 or newer and a native linker. On Windows, use the tested `x86_64-pc-windows-gnullvm` toolchain with Clang.
- Download `LFM3-1.7B-Q8_0.gguf` and compare its SHA-256 with the [pinned checkpoint](docs/MODELS.md#lfm3-17b).

**Terminal 1** (Bash or PowerShell). Start in a writable directory and replace `/path/to/` with the location of your download. This example keeps settings, tokens and weights in a new `inference-local` directory beside the checkout.

```sh
git clone https://github.com/giovannijecha/inference.git
cd inference
cargo build --release --locked --offline -p inference-control
./target/release/inference --config ../inference-local/inference.jsonc config init
mkdir ../inference-local/weights
cp /path/to/LFM3-1.7B-Q8_0.gguf ../inference-local/weights/
./target/release/inference --config ../inference-local/inference.jsonc serve
```

`config init` writes the settings file and two separate random tokens in `private/` beside it. It will not overwrite an existing settings file. `serve` runs in the foreground and prints `Inference ready at http://127.0.0.1:8080`. Leave it running and stop it later with Ctrl+C.

**Terminal 2**, from the repository root. Register the model by its filename relative to `weights`:

```sh
./target/release/inference --config ../inference-local/inference.jsonc models add lfm3 LFM3-1.7B-Q8_0.gguf --context 4096
```

`models add` records the file's SHA-256. `--context 4096` limits the first session to 4,096 tokens instead of the model's full context. The first request loads the model. Send it using either command below.

Bash:

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"lfm3","messages":[{"role":"user","content":"Name one planet."}],"max_tokens":16,"temperature":0}'
```

PowerShell:

```powershell
$body = @{
  model       = 'lfm3'
  messages    = @(@{ role = 'user'; content = 'Name one planet.' })
  max_tokens  = 16
  temperature = 0
} | ConvertTo-Json -Depth 4
$reply = Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8080/v1/chat/completions' -ContentType 'application/json' -Body $body
$reply.choices[0].message.content
```

The reply is a `chat.completion` object. The answer is in `choices[0].message.content`, and token counts are in `usage`.

> **Access:** By default the service listens only on `127.0.0.1`. Local inference requests need no token. The CLI reads the separate administrator token for management commands. [LAN access](docs/CONTROL.md#lan-access) requires authentication and uses **unencrypted HTTP**. Enable it only on a trusted network.

## Use an NVIDIA GPU

The CUDA build compiles its own kernels to PTX with Clang and loads them through the installed NVIDIA driver. You need:

- Clang with the NVPTX target. 0.1.0 was verified with Clang 22. Set `INFERENCE_CUDA_CLANG` if `clang` on `PATH` is the wrong compiler.
- An NVIDIA driver that supports PTX 8.7, and a GPU with compute capability 12.0. The kernels target `sm_120a`.

Stop the service, then rebuild with `cargo build --release --locked --offline -p inference-control --features cuda`. Set `"device": "cuda:0"` in `../inference-local/inference.jsonc` and repeat the `serve` command with the same `--config`. `config check` does not probe the GPU, so device errors show up when the service starts or a model loads.

## Models

| Model | Supported artifacts | Where tested in 0.1.0 |
|---|---|---|
| [LFM3-1.7B](docs/MODELS.md#lfm3-17b) | GGUF `Q8_0` | Regression baseline. CPU and CUDA on Windows and Ubuntu WSL2 |
| [Nanbeige4.3-3B](docs/MODELS.md#nanbeige43-3b) | GGUF `Q4_K_M`, `Q8_0`, `BF16`; BF16 Safetensors | CUDA on Ubuntu WSL2 |
| [Inkling 2 Mini](docs/MODELS.md#inkling-2-mini-nvfp4) | GGUF `NVFP4` | CUDA on Ubuntu WSL2 |
| [Qwen4-35B-A3B](docs/MODELS.md#qwen4-35b-a3b-ud-iq3_xxs) | Split GGUF `UD-IQ3_XXS` | Experimental on Windows |

**Qwen4 on Windows is experimental.** Loading the split checkpoint can put pressure on host memory. It is not qualified for unattended use. See [Models](docs/MODELS.md) for the exact checkpoints, tested configurations and pending checks. Format support alone does not guarantee that a checkpoint will load.

0.1.0 was built and tested on native Windows x86-64 with the Rust GNU/LLVM toolchain and on Ubuntu under WSL2. Windows MSVC, bare-metal Linux, system-wide installation, live `systemd` activation, live HTTPS `models pull` and multi-host LAN deployment are unverified.

## Known limits

- Inference is text-only. It has no multimodal input, arbitrary Jinja templates or multi-GPU tensor parallelism.
- On Linux and WSL, repeatedly loading and unloading models in one process can leave idle memory use elevated. Long-lived multi-model service is not yet qualified.
- Rust callers that share one `Arc<Model>` on CUDA across sessions must serialize their CUDA calls themselves. The HTTP service already does this.

## Documentation

| Guide | Covers |
|---|---|
| [CONTROL.md](docs/CONTROL.md) | Settings, paths, tokens, LAN access, every `inference` command, pulling weights, Linux user service |
| [API.md](docs/API.md) | Routes, authentication, Chat Completions, Responses, administration, errors |
| [MESSAGES.md](docs/MESSAGES.md) | Anthropic Messages subset, streaming and client tools |
| [MODELS.md](docs/MODELS.md) | Supported checkpoints, checksums and verification scope |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | Engine, service and control plane design |
| [PERFORMANCE.md](docs/PERFORMANCE.md) | Measuring performance; earlier results are in [PERFORMANCE-HISTORY.md](docs/PERFORMANCE-HISTORY.md) |
| [tools/README.md](tools/README.md) | Raw generation, verifiers, benchmarks, GPU and CUDA test suites |

## Development checks

These CPU-only checks need no model files, CUDA compiler or GPU:

```sh
cargo fmt --all -- --check
cargo clippy --locked --offline --workspace --all-targets -- -D warnings
cargo test --locked --offline --workspace --all-targets
```

## License

Inference is licensed under the [MIT License](LICENSE). Derived Unicode category data has its own [license notice](crates/engine/src/tokenizer/unicode_generated.rs). Model weights are not distributed and are governed by their publishers' licenses.
