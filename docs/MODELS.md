# Models

Model support is established against pinned artifacts. Merely using a known
container or architecture name does not establish compatibility. Download
weights from their publishers, keep them outside the repository, and verify
the complete artifact before loading it.

## LFM3-1.7B

| Field | Value |
|---|---|
| Publisher | [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/tree/cd0c74c575b5c416f3011b5b4c298077f26ca8c2) |
| Revision | `cd0c74c575b5c416f3011b5b4c298077f26ca8c2` |
| File | `LFM3-1.7B-Q8_0.gguf` |
| Size | 1,846,238,496 bytes |
| SHA-256 | `8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6` |
| Artifact license | [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/blob/cd0c74c575b5c416f3011b5b4c298077f26ca8c2/LICENSE) |

The verified profile contains 24 blocks: 13 gated causal short convolution
layers, six global attention layers, and five sliding attention layers.
The sliding attention window contains 256 tokens. The tokenizer uses the
LFM pre-tokenizer and byte BPE embedded in the artifact.

A reproducible CLI example:

```sh
cargo run --release --locked --offline -p inference-cli -- run "/path/to/LFM3-1.7B-Q8_0.gguf" "La capitale d'Italia è" --max-new-tokens 6 --context 128
```

The expected raw continuation is ` Roma. La città è situ`. The prompt token
IDs are `[2501, 36848, 277, 39211, 3292]`, and the generated IDs are
`[15740, 22, 1596, 19247, 3292, 2736]`.

The scalar backend and the exact-order `avx2-packed` path were checked on the
pinned artifact. The accelerated path requires x86-64 AVX2 and F16C.

The native CUDA backend was checked on the pinned artifact on Windows x86-64
and in native Linux executables under WSL, with a GeForce RTX 5070 Ti Laptop
GPU (compute capability 12.0). It retains the original Q8_0 weights, F32 KV
state, greedy IDs, and causal state through the 256-token window. Select a
CUDA-enabled build and `--device cuda` for default F32 activation compute;
`--cuda-compute q16` explicitly selects the verified fixed-point projection
profile. Other unverified architecture/device combinations fail explicitly.

## Qwen3-0.6B

| Field | Value |
|---|---|
| Publisher | [Qwen/Qwen3-0.6B-GGUF](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/23749fefcc72300e3a2ad315e1317431b06b590a) |
| Revision | `23749fefcc72300e3a2ad315e1317431b06b590a` |
| File | `Qwen3-0.6B-Q8_0.gguf` |
| Size | 639,446,688 bytes |
| SHA-256 | `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031` |
| Artifact license | Apache-2.0 |

The verified dense profile contains 28 blocks with hidden width 1,024,
16 query heads, eight KV heads, and head width 128. It uses tied output
weights, split-half rotary embeddings, and the Qwen2 byte-BPE tokenizer
profile. The scalar backend is the fixed regression path.

```sh
cargo run --release --locked --offline -p inference-cli -- run "/path/to/Qwen3-0.6B-Q8_0.gguf" "The capital of France is" --max-new-tokens 8 --context 128
```

The expected continuation is ` Paris. The capital of France is also`. The
prompt token IDs are `[785, 6722, 315, 9625, 374]`, and the generated IDs are
`[12095, 13, 576, 6722, 315, 9625, 374, 1083]`.

## Compatibility limits

Use `Get-FileHash -Algorithm SHA256` on Windows or `sha256sum` on Linux to
verify the downloaded file. The engine accepts a caller-supplied local path;
it does not fetch or convert weights.

- Little-endian, single-file GGUF v3; file limit 2 GiB, header limit 16 MiB.
- F32 vectors and F32 or Q8_0 matrices for the implemented architecture profiles.
- At most 1,024 session tokens and a 256 MiB KV budget. The input and requested
  output must fit the selected context. A checkpoint's training context does
  not override these engine limits.
- F32 reference activations and KV state. The explicit CUDA Q16 profile
  encodes Q8_0 projection inputs using block-scaled fixed-point values,
  while retaining F32 sequence state and logits. Raw UTF-8 byte-BPE input
  and greedy generation; no automatic BOS or chat template and no
  interpretation of control markers.
- Text only. CUDA is restricted to the verified LFM3 profile and device
  capability. No vision, tool execution, or model serving.

These are implementation limits, not claims about the models' full published
capabilities. Model licenses remain separate from the engine license.
