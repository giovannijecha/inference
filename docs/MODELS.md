# Models

Inference supports four model architectures through built-in adapters.
Support is established against pinned, SHA-256-verified artifacts: a file
that merely has a matching container format or architecture name is not
thereby compatible. Unsupported variants, tensor encodings and modalities
fail explicitly at load time.

No weights are distributed with Inference. Download them from their
publishers, keep them outside the repository and verify their checksums
before loading. Model weights are governed by their publishers' licenses.

## At a glance

| Model | Architecture | Artifacts | Verified in 0.1.0 |
|---|---|---|---|
| [LFM3-1.7B](#lfm3-17b) | Gated short convolutions with global and sliding GQA | `Q8_0` GGUF | CPU and CUDA regression baseline on Windows and Ubuntu WSL2 |
| [Nanbeige4.3-3B](#nanbeige43-3b) | Looped dense GQA | GGUF `Q4_K_M`, `Q8_0`, `BF16`; BF16 Safetensors | CUDA on Ubuntu WSL2: `BF16 strict` at `C = 1`, `Q4_K_M balanced` at `C = 1`, `2`, `4` |
| [Inkling 2 Mini](#inkling-2-mini-nvfp4) | Looped routed MoE, 26B total / 5.4B active | `NVFP4` GGUF | CUDA on Ubuntu WSL2: `C = 1` at context 4,608, `balanced` F16 KV and `strict` F32 |
| [Qwen4-35B-A3B](#qwen4-35b-a3b-ud-iq3_xxs) | Beyond-memory sparse hybrid MoE | `UD-IQ3_XXS` split GGUF | Experimental on Windows; three real-hardware checks deferred to `0.1.x` |

`C` is the number of concurrent decode lanes. The 0.1.0 real-checkpoint CUDA
checks ran on a GPU with 12 GiB of VRAM. Capabilities listed below as
*capacity* are implemented by the adapter, but not all of them were re-run
with real checkpoints for 0.1.0. Earlier measurements are
archived in the [performance history](PERFORMANCE-HISTORY.md).

## Verify and register a checkpoint

Compare the file's SHA-256 with the value published here or by the model's
publisher.

```bash
sha256sum LFM3-1.7B-Q8_0.gguf
```

```powershell
Get-FileHash -Algorithm SHA256 .\LFM3-1.7B-Q8_0.gguf
```

`Get-FileHash` prints the digest in upper case; the comparison is not case
sensitive.

Then register the file with [`inference models add`](CONTROL.md#registering-models),
or let [`inference models pull`](CONTROL.md#pulling-weights) download and
verify selected files from a pinned commit. For a split GGUF, keep all parts
together and register the first shard. `inference models verify ID` rehashes
every recorded file. The service never fetches or converts weights on its
own.

A configured context is a capacity ceiling. Occupancy, concurrency and the KV
tier actually used depend on placement and free memory.

## LFM3-1.7B

The fixed regression baseline, kept across milestones so CPU and CUDA results
stay comparable.

| Field | Value |
|---|---|
| Publisher | [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/tree/cd0c74c575b5c416f3011b5b4c298077f26ca8c2) |
| Revision | `cd0c74c575b5c416f3011b5b4c298077f26ca8c2` |
| File | `LFM3-1.7B-Q8_0.gguf` |
| Size | 1,846,238,496 bytes |
| SHA-256 | `8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6` |
| Artifact license | [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/blob/cd0c74c575b5c416f3011b5b4c298077f26ca8c2/LICENSE) |

The verified profile has 24 blocks: 13 gated causal short-convolution layers,
6 global attention layers and 5 sliding attention layers (window 256). The
tokenizer uses the embedded LFM2 byte-BPE pre-tokenizer and the verified plain
non-thinking LFM3 chat framing.

**Verified in 0.1.0:** CPU with the `scalar`, `avx2-packed` and `avx-vnni`
kernels (up to 2 decode lanes on packed CPU kernels) and CUDA with `balanced`
and `strict` F32 (up to 8 decode lanes, Radix and SSD prefix cache), on native
Windows GNU/LLVM and Ubuntu WSL2.

**Quick raw-generation check.** This runs the model without chat framing
through the [development tools](../tools/README.md):

```bash
cargo run --release --locked --offline -p inference-tools --bin run -- "/path/to/LFM3-1.7B-Q8_0.gguf" "La capitale d'Italia è" --max-new-tokens 6 --context 128
```

Expected prompt IDs: `[2501, 36848, 277, 39211, 3292]`. Expected raw greedy
continuation: ` Roma. La città è situ` (`[15740, 22, 1596, 19247, 3292, 2736]`).

## Nanbeige4.3-3B

Looped dense GQA checkpoint (`nanbeige`): 22 physical layers looped twice into
44 logical layers, head dimension 128, SentencePiece `llama` tokenizer, ChatML
framing with tool calling, native context 131,072.

| Artifact | Size | Format | Role |
|---|---:|---|---|
| `Nanbeige4.3-3B-Q4_K_M.gguf` | ~2.60 GiB | GGUF v3 (`Q4_K`, `Q5_K`, `Q6_K`) | Primary dense serving and long-prefill target |
| `Nanbeige4.3-3B-Q8_0.gguf` | ~4.13 GiB | GGUF v3 (`Q8_0`) | High-precision quantized baseline |
| `Nanbeige4.3-3B-BF16.gguf` / Safetensors | ~7.77 GiB | GGUF v3 / Hugging Face Safetensors (`BF16`) | Full-vocabulary KL teacher and resident BF16 target |

**Verified in 0.1.0:** real-checkpoint CUDA runs on Ubuntu WSL2 (12 GiB VRAM)
observed `BF16 strict` at `C = 1` and `Q4_K_M balanced` at `C = 1`, `C = 2`
and `C = 4`, including transitions between packed prefill, single-sequence
and batched decode, and Radix and SSD prefix caching. Tokenization showed zero
mismatches across 86 test strings (24,791 tokens, including all 77 sealed
corpus prompts).

**Capacity:** the loader also accepts `Q8_0` GGUF and BF16 Safetensors. The
adapter implements `balanced` CUDA execution with `F16`, `Q8_0` and `Q4_0`
paged KV caches, a zero-copy Radix prefix cache, the persistent SSD prefix
cache, continuous batching up to `C = 16` with CUDA Graphs, and adaptive
n-gram speculation.

**Historical (pre-0.1.0):** earlier `Q8_0`, `C = 16`, 77-case
full-vocabulary KL and 128K needle checks are archived in the
[performance history](PERFORMANCE-HISTORY.md).

## Inkling 2 Mini (`NVFP4`)

Looped routed MoE checkpoint (`inkling2_loop`): 24 physical layers with core
layers `6..18` looped three times into 48 logical layers, 128 experts with
top-8 routing, 26B total and 5.4B active parameters, `o200k` `Inkling2`
tokenizer, context 131,072.

| Field | Value |
|---|---|
| File | `Inkling-2-Mini-NVFP4.gguf` |
| Size | ~16.42 GiB |
| SHA-256 | `d4fcaf47c7f3efbbe057bcf2e516076b7a517017308284b2032c92851edfbd37` |
| Primary encoding | Hardware Blackwell `NVFP4` (`GGML_TYPE_NVFP4 = 40`) plus `Q8_0` |

The adapter composes Block AttnRes, low-rank loop control gates, static and
dynamic causal short convolutions, 40 sliding-window (1,024) and 8 global
relative-bias attention layers with attention sinks, and SiTU routed MoE. An
execution-weighted placement planner keeps the three-times-looped core fully
GPU-resident and serves the outer experts from a disjoint pinned-RAM GPU LRU
cache, so decoding reads no expert weights from disk.

**Verified in 0.1.0:** real-checkpoint CUDA runs on Ubuntu WSL2 (12 GiB VRAM)
observed `C = 1` at context 4,608 in both `balanced` (F16 KV) and `strict`
(F32), including core and outer CUDA Graph replay and recapture, Radix and SSD
prefix recovery, and live host-expert and post-softcap sampling fallback.
Tokenization showed zero mismatches across 84 test strings (317,800 tokens).

**Capacity:** fixed-size sliding-window KV rings keep a floor of `Q8_0` while
global layers support `F16`, `Q8_0` and `Q4_0`, with persistent SSD prefix
caching and continuous batching up to `C = 16`.

**Historical (pre-0.1.0):** earlier sealed-corpus `Q8_0`/`Q4_0` KV, 32K and
128K needle, and `C = 2` / `C = 16` runs are archived in the
[performance history](PERFORMANCE-HISTORY.md).

Unsupported variants (`loop.varying = true`, vision or `mmproj` tensors) fail
explicitly at load time.

## Qwen4-35B-A3B (`UD-IQ3_XXS`)

Beyond-memory sparse hybrid MoE checkpoint (`qwen4exp`): 40 main layers (30
Gated DeltaNet and 10 Lightning sparse-indexer gated GQA) plus a native
`blk.40` multi-token-prediction (MTP) layer, 256 experts with top-8 routing,
lazy per-layer embeddings (PLE), full native context 1,048,576.

| Field | Value |
|---|---|
| Files | `Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf` and `-00002-of-00002.gguf` (split GGUF v3) |
| Total size | 28,735,222,048 bytes (~26.76 GiB) |
| Primary encodings | `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `IQ4_NL`, `Q4_K`, `Q8_0` |

> **Experimental on Windows in 0.1.0.** The Qwen4 adapter is included, but
> Windows Qwen4 support is experimental and not qualified for dependable
> unattended use, and no other platform is qualified by implication. Loading
> this split beyond-memory checkpoint can run into host memory pressure
> alongside other memory use on the machine; keep the built-in memory and
> reserve checks enabled.

**Capacity:**

- Split GGUF loading with lazy disk-backed PLE (`LazyTensor`, positioned
  reads) and a disjoint pinned-RAM GPU LRU expert cache with double-buffered
  PCIe MoE streaming, under host and device budgets chosen by the planner.
  Expert placement can change arithmetic, so SSD cache entries are isolated
  by arithmetic class.
- Indexer-driven tiered sparse KV (`Vram`, `PinnedHost` or `SsdBacked`) up to
  the native 1,048,576-token context, with persistent SSD prefix caching.

**Speculative decoding defaults.** On CUDA `balanced`, omitting both
`speculation` and `mtp_depth` selects target-only decoding (`off`,
`mtp_depth = 0`), so greedy generation is not routed through drafting that
depends on wall-clock timing. `Model::set_mtp_draft_depth` cannot enable MTP
on an implicit `balanced` load or on an explicit `off` or `ngram` load.

- `inference serve` has no speculation setting in 0.1.0 and always uses this
  target-only default.
- MTP is opt-in only through library `LoadOptions` or the `inference-tools`
  `run` binary: `--speculation auto|mtp`, or `--mtp-depth 1..=2`. Passing
  `--mtp-depth` alone selects adaptive `auto`, not fixed `mtp`.
- Explicit `auto` can vary its verification schedule with step timing.
  Explicit `mtp` on CUDA `balanced` is not guaranteed to match direct
  target-only greedy output token for token, and no distributional
  equivalence of sampled output is claimed across routes.

**Unverified in 0.1.0 and deferred to `0.1.x`.** Three real-hardware Windows
checks have not been run:

1. explicit `Off` SSD prefix restore and paired fixed-seed sampled control;
2. explicit `Mtp` depth-2 SSD cache isolation and positive drafting;
3. authenticated loaded-model `GET /health?detail=1` in `inference serve`.

**Historical long-context record (pre-0.1.0, not 0.1.0 qualification).** An
earlier Windows run on one workstation with 12 GiB VRAM and 32 GiB RAM, using
the `UD-IQ3_XXS` mixed weights, configured a capacity of 1,048,576 tokens,
supplied 1,024,052 actual input IDs and recovered three requested codes. See
[restored context and correctness](PERFORMANCE-HISTORY.md#restored-context-and-correctness)
and the
[Windows long-context records](PERFORMANCE-HISTORY.md#windows-native-qwen4-35b-a3b-long-context-44k-125k-and-measured-1m-capability).
That record does not qualify every token position, other weight
quantizations, general task quality, other platforms, current-release timing
or comparative speed.

## Compatibility limits

- **Containers:** GGUF v3 (single file and split) and Hugging Face
  Safetensors. Both are validated as untrusted input: bounds, alignment,
  shapes, integer overflow and JSON depth limits.
- **Context:** each checkpoint's native context limit is enforced, with a
  global maximum of 1,048,576 tokens (`MAX_CONTEXT_TOKENS`).
- **Modalities:** text-only inference, including structured chat, client tool
  calls and JSON Schema output. Vision and audio inputs are rejected.
- **Templates:** only verified chat framings are used. Arbitrary Jinja
  templates are not executed, and the service requires a model with a
  verified text chat profile.
- **Licenses:** model weights remain governed by their publishers' licenses.
