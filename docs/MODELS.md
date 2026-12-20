# Models

Model support is established against pinned, SHA-256-verified artifacts.
Merely matching a container or architecture name does not establish
compatibility. Download weights from their publishers, keep them outside the
repository, and verify checksums before loading.

Use [Control](CONTROL.md) to register an existing artifact or pull selected
files explicitly. For a split GGUF, keep all parts together, register the
first shard and verify the entire recorded file set with
`inference models verify ID`. The catalog stores file hashes separately
from execution settings. A context ceiling describes capacity. Occupancy,
concurrency and the actual KV tier depend on placement and free memory.

## LFM3-1.7B

Fixed regression baseline retained across milestones for comparable CPU and
CUDA verification.

| Field | Value |
|---|---|
| Publisher | [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/tree/cd0c74c575b5c416f3011b5b4c298077f26ca8c2) |
| Revision | `cd0c74c575b5c416f3011b5b4c298077f26ca8c2` |
| File | `LFM3-1.7B-Q8_0.gguf` |
| Size | 1,846,238,496 bytes |
| SHA-256 | `8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6` |
| Artifact license | [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/blob/cd0c74c575b5c416f3011b5b4c298077f26ca8c2/LICENSE) |

The verified profile contains 24 blocks: 13 gated causal short-convolution
layers, 6 global attention layers, and 5 sliding attention layers (window 256).
The tokenizer uses the embedded LFM2 byte-BPE pre-tokenizer and verified
plain non-thinking LFM3 chat framing.

Reproducible CLI check:

```sh
cargo run --release --locked --offline -p inference-tools --bin run -- "/path/to/LFM3-1.7B-Q8_0.gguf" "La capitale d'Italia è" --max-new-tokens 6 --context 128
```

Expected prompt IDs: `[2501, 36848, 277, 39211, 3292]`. Expected raw greedy
continuation: ` Roma. La città è situ` (`[15740, 22, 1596, 19247, 3292, 2736]`).

Verified backends: CPU (`Scalar`, `Avx2Packed`, `AvxVnni`, up to 2 decode lanes
on packed CPU) and CUDA (`balanced` default and `strict` F32, up to 8 decode
lanes, Radix and SSD prefix cache).

## Nanbeige4.3-3B

Looped dense GQA checkpoint (`nanbeige`, 22 physical layers looped 2× into 44
logical layers, `D = 128`, SentencePiece `llama` tokenizer, ChatML + tool
calling framing, native context `131,072`).

| Artifact | Size | Format | Role |
|---|---:|---|---|
| `Nanbeige4.3-3B-Q4_K_M.gguf` | ~2.60 GiB | GGUF v3 (`Q4_K`, `Q5_K`, `Q6_K`) | Primary dense serving & long-prefill target |
| `Nanbeige4.3-3B-Q8_0.gguf` | ~4.13 GiB | GGUF v3 (`Q8_0`) | High-precision quantized baseline |
| `Nanbeige4.3-3B-BF16.gguf` / Safetensors | ~7.77 GiB | GGUF v3 / HF Safetensors (`BF16`) | Full-vocabulary KL teacher & resident BF16 target |

Supported capabilities and 0.1.0 verification scope:
- 0 tokenization mismatches across 86 test strings (24,791 tokens, including
  all 77 sealed corpus prompts).
- Architectural capacity covers `balanced` CUDA execution across `F16`, `Q8_0`,
  and `Q4_0` paged KV caches, zero-copy Radix prefix cache, persistent SSD
  prefix cache, continuous batching up to `C = 16` with CUDA Graphs, and
  adaptive n-gram speculation.
- 0.1.0 real-checkpoint CUDA verification on Ubuntu WSL2 (12 GiB VRAM) observed
  `BF16 strict` (`C = 1`) and `Q4_K_M balanced` (`C = 1`, `C = 2`, and `C = 4`,
  including packed/single/batch transitions and Radix/SSD prefix caching).
  Supported loader formats retain `Q8_0` and Safetensors alongside `Q4_K_M` and
  `BF16`; earlier `Q8_0`, `C = 16`, 77-case full-vocabulary KL, and `128K`
  needle checks are preserved as historical pre-0.1.0 records in
  [Performance](PERFORMANCE.md).

## Inkling 2 Mini (`NVFP4`)

Looped routed MoE checkpoint (`inkling2_loop`, 24 physical layers with core
layers `6..18` looped 3× into 48 logical layers, 128 experts top-8, `26B` total
/ `5.4B` active parameters, `o200k` `Inkling2` tokenizer, `131,072` context).

| Field | Value |
|---|---|
| File | `Inkling-2-Mini-NVFP4.gguf` |
| Size | ~16.42 GiB |
| SHA-256 | `d4fcaf47c7f3efbbe057bcf2e516076b7a517017308284b2032c92851edfbd37` |
| Primary encoding | Hardware Blackwell `NVFP4` (`GGML_TYPE_NVFP4 = 40`) + `Q8_0` |

Supported capabilities and 0.1.0 verification scope:
- 0 tokenization mismatches across 84 test strings (317,800 tokens).
- Composes Block AttnRes, low-rank loop control gates, static and dynamic
  causal short convolutions, 40 sliding-window (`1,024`) + 8 global
  relative-bias attention layers with attention sinks, and SiTU routed MoE.
- Execution-weighted `PlacementPlanner` places the 3×-looped core `100%`
  GPU-resident and manages outer experts via a disjoint pinned-RAM GPU LRU
  cache (`0 B/tok` disk I/O during decode).
- Fixed-size sliding-window KV rings retain a `>= Q8_0` floor while global
  layers support `F16`, `Q8_0`, and `Q4_0`, persistent SSD prefix caching, and
  continuous batching capacity up to `C = 16`.
- 0.1.0 real-checkpoint CUDA verification on Ubuntu WSL2 (12 GiB VRAM) observed
  `C = 1` at `context = 4608` in both `balanced F16` and `strict F32`
  (including core and outer CUDA Graph replay/recapture, Radix/SSD prefix
  recovery, and live host-expert and post-softcap sampling fallback). Earlier
  sealed-corpus `Q8_0`/`Q4_0` KV, `32K`/`128K` needle, and `C = 2`/`C = 16`
  runs are archived as historical pre-0.1.0 records in
  [Performance](PERFORMANCE.md).
- Unsupported variants (`loop.varying = true`, vision/`mmproj` tensors) fail
  explicitly on load.

## Qwen4-35B-A3B (`UD-IQ3_XXS`)

Beyond-memory sparse hybrid MoE checkpoint (`qwen4exp`, 40 main layers: 30
Gated DeltaNet + 10 Lightning sparse-indexer gated GQA, plus native `blk.40`
MTP layer; 256 experts top-8; lazy per-layer embeddings; full native context
`1,048,576`).

| Field | Value |
|---|---|
| Files | `Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf` + `00002-of-00002` (split GGUF v3) |
| Total size | 28,735,222,048 bytes (~26.76 GiB) |
| Primary encodings | `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `IQ4_NL`, `Q4_K`, `Q8_0` |

Supported capabilities and 0.1.0 verification scope:
- Split GGUF loading with lazy disk-backed PLE (`LazyTensor`, `pread`/`seek_read`)
  and disjoint pinned-RAM GPU LRU + double-buffered PCIe MoE streaming under
  planner-selected host and device budgets. Expert placement can change
  arithmetic. SSD entries are isolated by arithmetic class.
- Indexer-driven tiered sparse KV capacity (`Vram`, `PinnedHost`, or `SsdBacked`)
  up to native `1,048,576` context with persistent SSD prefix caching.
- Native `blk.40` MTP speculative decoding. On CUDA `balanced`, omitting
  both `speculation` and `mtp_depth` defaults to target-only (`off`,
  `mtp_depth = 0`) so greedy generation is not routed through
  wall-clock-driven drafting; `Model::set_mtp_draft_depth` cannot enable MTP on
  an implicit (or explicit `off`/`ngram`) CUDA `balanced` load. Opt in through
  library `LoadOptions` or the `inference-tools` `run` binary (`--speculation
  auto|mtp` or `--mtp-depth 1..=2`; passing `--mtp-depth` alone selects
  adaptive `auto`, not fixed `mtp`). `inference serve` has no speculation
  setting in 0.1.0 and uses this target-only default. Explicit `auto` can vary
  its verify schedule with step timing, and explicit `mtp` on CUDA `balanced`
  is not guaranteed to match direct target-only greedy output token-for-token;
  sampled-output distributional equivalence across routes is not claimed.
- **Experimental Windows status in 0.1.0 and deferred `0.1.x` checks:** The
  Qwen4 adapter is retained in 0.1.0, but Windows Qwen4 support is experimental
  and is not qualified for dependable unattended use (no other platform is
  qualified by implication). Loading this split beyond-memory checkpoint can
  encounter host memory pressure alongside other host memory usage; keep
  built-in memory and reserve checks enabled. Three real-hardware 0.1.0 Windows
  checks remain unverified and are deferred to `0.1.x`:
  1. explicit `Off` SSD prefix restore and paired fixed-seed sampled control;
  2. explicit `Mtp` depth-2 SSD cache isolation and positive drafting;
  3. authenticated loaded-model `/health?detail=1` in `inference serve`.
- **Historical pre-0.1.0 long-context observation (distinct from 0.1.0
  qualification):** An earlier Windows run on one 12 GiB VRAM / 32 GiB RAM
  workstation with `UD-IQ3_XXS` mixed weights exercised `1,048,576` configured
  capacity against `1,024,052` actual input IDs and recovered three requested
  codes (see [Performance](PERFORMANCE.md#restored-context-and-correctness)
  and [Windows Native long-context records](PERFORMANCE.md#windows-native-qwen4-35b-a3b-long-context-44k-125k-and-measured-1m-capability)).
  That historical record is distinct from 0.1.0 qualification and does not
  qualify every token position, other weight quantizations, general task
  quality, other platforms, or current-release timing or comparative speed.

## Compatibility limits

Verify downloaded files with `Get-FileHash -Algorithm SHA256` (Windows) or
`sha256sum` (Linux). For a pinned catalog entry, `inference models verify ID` rehashes the
recorded files. The service never fetches or converts weights automatically.

- GGUF v3 (single and split) and HuggingFace Safetensors containers are
  validated as untrusted input (bounds, alignment, shapes, overflow, and
  JSON depth limits).
- Each checkpoint's native context limit is enforced explicitly (`MAX_CONTEXT_TOKENS = 1,048,576`).
- Text-only inference and structured chat/tool/JSON-Schema serving; vision and
  audio modalities are rejected explicitly.
- Model weights remain governed by their respective publisher licenses.
