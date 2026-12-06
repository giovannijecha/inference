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
GPU (compute capability 12.0). It retains the original Q8_0 weights and F32
KV state. Select a CUDA-enabled build and `--device cuda` for default F32
activation compute; `--cuda-compute q16` explicitly selects the fixed-point
projection profile. Other unverified architecture/device combinations fail
explicitly. See [Performance](PERFORMANCE.md) for the numerical gates and
populated-context coverage.

## Text conversation

The pinned GGUF contains the LFM3 chat template and associated control
tokens. Inference recognizes this exact template profile and token
inventory; it does not execute arbitrary Jinja. A checkpoint with a missing
or unrecognized chat template may still support raw continuation if its
model and tokenizer configuration are supported.

The supported mode is text-only, with an optional system message and user
and assistant turns. The adapter inserts verified BOS and turn controls and
the plain non-thinking assistant prefix. Literal control spellings in raw
message content do not become role delimiter IDs. Generated end tokens
stop the reply before emission. Completed replies retain their exact token
IDs and a canonical end-of-turn frame, including when capped by the output
budget. Unexpected non-text generation tokens are rejected instead of being
silently retained as role controls. Literal user-defined text markers, if
generated, remain text; the non-thinking prompt does not guarantee that a
model never emits such spellings. This token-native history does not re-render
or re-tokenize earlier replies through the full embedded template.
Thinking-mode history rewriting, tools, and multimodal template branches
are not supported.

## Compatibility limits

Use `Get-FileHash -Algorithm SHA256` on Windows or `sha256sum` on Linux to
verify the downloaded file. The engine accepts a caller-supplied local path;
it does not fetch or convert weights.

- Little-endian, single-file GGUF v3; file limit 2 GiB, header limit 16 MiB.
- F32 vectors and F32 or Q8_0 matrices for the implemented architecture profile.
- At most 4,096 session tokens and a conservative 256 MiB KV budget. The
  checkpoint declares a training context of 262,144 tokens; this does not
  override the engine's independently verified limit. The input, requested
  output and (for conversation) closing frame must fit the remaining context.
  Multicore execution, CUDA decode cohorts and concurrent serving do not
  extend the per-session limit. Independent sessions share immutable model
  weights, not their KV or conversation history.
- F32 reference activations and KV state. The explicit CUDA Q16 profile
  encodes Q8_0 projection inputs using block-scaled fixed-point values,
  while retaining F32 sequence state and logits.
- Raw UTF-8 byte-BPE, greedy or sampled generation, the verified plain
  text conversation profile, and the documented [local text API](API.md).
  No general chat-template interpreter, tool calling or vision.

These are implementation limits, not claims about the model's full published
capabilities. Model licenses remain separate from the engine license.
