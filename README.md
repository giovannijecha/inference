# Inference

Inference is a local language model engine written in Rust and CUDA C++. It reads GGUF and Safetensors checkpoints directly and runs them with its own x86-64 CPU and NVIDIA GPU kernels. The Rust workspace has no third-party crate dependencies.

[Embed the engine in Rust](#use-the-rust-library) or [run a local HTTP server](#quick-start). The server supports streaming and implements subsets of [Chat Completions and Responses](docs/API.md) and [Anthropic Messages](docs/MESSAGES.md).

[**v0.1.0**](https://github.com/giovannijecha/inference/releases/tag/v0.1.0) is a source-only pre-release. Build the CLI from source and supply your own model weights.

## Models

| Checkpoint | Weight formats | Tested configurations in 0.1.0 |
|---|---|---|
| [LFM3-1.7B](docs/MODELS.md#lfm3-17b) | GGUF `Q8_0` | CPU and CUDA on Windows and Ubuntu under WSL2 |
| [Nanbeige4.3-3B](docs/MODELS.md#nanbeige43-3b) | GGUF `Q4_K_M`, `Q8_0`, `BF16`; BF16 Safetensors | CUDA on Ubuntu under WSL2: `BF16` and `Q4_K_M` |
| [Inkling 2 Mini](docs/MODELS.md#inkling-2-mini-nvfp4) | GGUF `NVFP4` | Single-session CUDA on Ubuntu under WSL2 |
| [Qwen4-35B-A3B](docs/MODELS.md#qwen4-35b-a3b-ud-iq3_xxs) | Split GGUF `UD-IQ3_XXS` | Experimental on Windows; loading can put pressure on host memory |

Start with LFM3 for a CPU-only setup. For other models, check the [exact artifacts and hardware coverage](docs/MODELS.md) before downloading. Qwen4 on Windows is not qualified for unattended use.

## How it works

```mermaid
flowchart LR
    HTTP[HTTP clients] --> Server[Registry and scheduler]
    Server --> Runtime[Model and session]
    Rust[Rust application] --> Runtime
    Runtime --> Adapter[Model adapter]
    Adapter --> CPU[x86-64 CPU]
    Adapter --> GPU[NVIDIA CUDA]
```

**At load time**, the engine selects an adapter from the checkpoint metadata. The adapter defines the layers, their execution order and the state each layer needs. For example, Nanbeige runs 22 physical layers twice, while Qwen4 can stream selected experts from host memory to the GPU.

**During generation**, sessions share model weights but keep their own token positions and layer state. The server batches compatible requests. When two prompts start with the same tokens, the engine can reuse the matching prefix from RAM or restore it from an SSD after a restart.

See [the path of a request](docs/ARCHITECTURE.md#life-of-a-request) for how the server admits work, schedules batches and streams tokens back to clients.

## Quick start

This example runs LFM3 on the CPU. You need Git, [Rust](https://www.rust-lang.org/tools/install) 1.95 or newer and a native linker. On Windows, the tested toolchain is `x86_64-pc-windows-gnullvm` with Clang. No GPU or CUDA compiler is needed.

### 1. Build the CLI

Run these commands in Bash or PowerShell from a writable directory:

```sh
git clone https://github.com/giovannijecha/inference.git
cd inference
cargo build --release --locked --offline -p inference-control
```

### 2. Start the server

Download [LFM3-1.7B-Q8_0.gguf](docs/MODELS.md#lfm3-17b) and check its SHA-256 against the pinned digest. Replace `/path/to/` below with the directory containing the file.

```sh
./target/release/inference --config ../inference-local/inference.jsonc config init
mkdir ../inference-local/weights
cp "/path/to/LFM3-1.7B-Q8_0.gguf" ../inference-local/weights/
./target/release/inference --config ../inference-local/inference.jsonc serve
```

`config init` creates the settings file and two tokens outside the checkout. It refuses to overwrite an existing configuration. On subsequent runs, use just the `serve` command.

Leave this terminal open when you see `Inference ready at http://127.0.0.1:8080`. Stop the server with Ctrl+C.

### 3. Register the model and send a message

In a **second terminal**, from the repository root, register the file once. Its path is relative to the configured `weights` directory.

```sh
./target/release/inference --config ../inference-local/inference.jsonc models add lfm3 LFM3-1.7B-Q8_0.gguf --context 4096
```

The server records the file's SHA-256 and a context limit of 4,096 tokens for `lfm3`. The first request loads the weights.

**Bash**

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"lfm3","messages":[{"role":"user","content":"Name one planet."}],"max_tokens":16,"temperature":0}'
```

<details>
<summary>PowerShell</summary>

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

</details>

The response contains the answer in `choices[0].message.content` and token counts in `usage`. If the service is unreachable, check `http://127.0.0.1:8080/health`. A healthy service can still have an empty catalog; use `models list` with the same `--config` to check registration.

> **Network access:** The default listener accepts local inference requests without a token. The CLI reads a separate administrator token for management commands. [LAN access](docs/CONTROL.md#lan-access) requires authentication and uses **unencrypted HTTP**. Enable it only on a trusted network.

## Use an NVIDIA GPU

The CUDA build compiles kernels to PTX with Clang's NVPTX backend. It targets `sm_120a` and requires compute capability 12.0 and an NVIDIA driver that supports PTX 8.7. We tested Clang 22. Set `INFERENCE_CUDA_CLANG` to the compiler path if the `clang` on `PATH` lacks NVPTX.

Stop the server before replacing the executable:

```sh
cargo build --release --locked --offline -p inference-control --features cuda
```

Set `"device": "cuda:0"` in `../inference-local/inference.jsonc` and repeat the `serve` command. `config check` validates settings without probing the GPU.

## Use the Rust library

The `inference-engine` crate works without the HTTP server. For a Cargo project beside this checkout, add `inference-engine = { path = "../inference/crates/engine" }` under `[dependencies]` in `Cargo.toml`.

```rust
use inference_engine::Model;

fn main() -> inference_engine::Result<()> {
    let model = Model::load("../inference-local/weights/LFM3-1.7B-Q8_0.gguf")?;
    let output = model.generate("The capital of Italy is", 16, 4096)?;
    println!("{}", output.text);
    Ok(())
}
```

Run from the application's root. `Model::load` uses the scalar CPU backend. `generate` continues the raw prompt without a chat template, generating up to 16 tokens in a 4,096-token context.

## Limits

- Inference handles text only. It does not execute arbitrary Jinja templates or split a model across multiple GPUs.
- Direct Rust callers sharing one `Arc<Model>` across CUDA sessions must serialize CUDA calls. The HTTP scheduler does this for you.
- Repeated model switches on Linux and WSL can leave idle memory use elevated. Long-running multi-model service is not yet qualified.
- Windows MSVC, bare-metal Linux, system-wide installation, live `systemd` activation, HTTPS `models pull` and multi-host LAN deployment are unverified in 0.1.0.

## Documentation

| Task | Guide |
|---|---|
| Choose weights and check compatibility | [Models](docs/MODELS.md) |
| Configure the server, tokens and cache | [CLI and settings](docs/CONTROL.md) |
| Build a client or stream responses | [HTTP API](docs/API.md) · [Messages](docs/MESSAGES.md) |
| Trace a request through the engine | [Architecture](docs/ARCHITECTURE.md) |
| Measure a workload and interpret timings | [Performance](docs/PERFORMANCE.md) · [Historical results](docs/PERFORMANCE-HISTORY.md) |
| Run benchmarks and verification suites | [Development tools](tools/README.md) |

## Development checks

These CPU-only checks need no weights, CUDA compiler or GPU:

```sh
cargo fmt --all -- --check
cargo clippy --locked --offline --workspace --all-targets -- -D warnings
cargo test --locked --offline --workspace --all-targets
```

## License

Inference is licensed under the [MIT License](LICENSE). Derived Unicode category data has a [separate license notice](crates/engine/src/tokenizer/unicode_generated.rs). Model weights remain subject to their publishers' licenses.
