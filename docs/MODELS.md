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

An experimental strict F32 attention path independently populated 65,536
tokens on both Windows and native Ubuntu WSL against a fixed packed CPU
anchor. It retained every next-token winner and met the full-logit F32
tolerance. That path remains test-only; its result does not establish
qualified 64K API, Q16 or concurrent production configurations.

## Mellum2.1-12B-A2.5B-Thinking

The verified Q8_0 artifact is `Mellum2.1-12B-A2.5B-Thinking-Q8_0.gguf`.
It contains 12,925,417,760 bytes and has SHA-256
`69e0ac02a16586c2c9e991f1e3b8a1eb403882e7ab9e69ea01eb23dbbbc6841f`.
Use revision `42f68c5f53975b7b88bd6dca61161ae88dc3c149`. [Publisher GGUF files](https://huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF/tree/42f68c5f53975b7b88bd6dca61161ae88dc3c149)

Additional pinned development artifacts from that revision are:

| File suffix | Bytes | SHA-256 |
|---|---:|---|
| `-Q6_K.gguf` | 10,879,834,400 | `12aec619f6a2c82b1ea8998f03665b3b5fc5bb758af97efdf4b1ec7a822b8668` |
| `-Q4_K_M.gguf` | 8,071,295,264 | `ecc4d5b8107fc219e23c494b2d107552137637b6c6002ee713e0ba8af7fa2755` |
| `mtp-Mellum2.1-12B-A2.5B-Thinking-BF16.gguf` | 1,766,609,280 | `9c7b2c37dcdcb28140118debc81175cfc22bb00a7aa51bcaf0be1768bcfd139b` |

The Q6_K and Q4_K_M development profiles have original encoded matrix
and routed execution primitives, exercised with the actual model tensors.
Their strict numerical, long-context and quality qualification remains
separate from Q8_0. The native BF16 artifact above is a draft head, not
general resident BF16 base-model support.

Each of the 28 layers selects eight of 64 experts. The model has roughly
12 billion total and 2.5 billion active parameters per token. Seven layers
use global grouped-query attention with YaRN rotary embeddings. The other
21 attend to a trained 1,024-token window. The router normalizes the
selected probabilities before combining the expert outputs.

Two short greedy probes used a configured 512-token session. The raw prompt
`2 + 2 =` tokenized as `[52, 523, 255, 52, 346]` and generated
`[255, 54, 233, 233, 1901, 46, 255, 54]`. The Thinking frame for
`What is 2 + 2?` contained 16 input IDs and generated
`[23, 233, 20320, 46, 302, 1297, 6617, 46]`. ID 23 opens the reasoning
segment. Windows scalar, Windows packed CPU and native Linux packed CPU
under WSL agreed on every generated ID. The Windows scalar and packed
paths also matched on every full-vocabulary logit fingerprint. Both probes
stopped at the eight-token test budget.

With 24 packed CPU threads, Q8_0 populated a 16,384-token session on
Windows and native Ubuntu under WSL. Each run evaluated 16,320 input IDs
followed by 64 prescribed continuations. All 65 next-token winners
matched across systems. Across the 98,304 logits at each endpoint, the
maximum Windows/Linux differences were 0.033344 after prefill and
0.025921 after the final step. Those differences exceed the strict
0.0001 numerical threshold.

On Windows and native Linux under WSL, `--device cuda --gpu-layers 12`
and `--kernel avx2-packed --threads 24` placed the first 16 layers on CPU
and the final 12 layers and output head on the RTX 5070 Ti Laptop GPU.
The retained-session endpoint produced all eight Thinking-frame IDs above.
Terminal chat and the Responses API returned the same text.

The matching `mtp-Mellum2.1-12B-A2.5B-Thinking-BF16.gguf` can be attached
with `--draft FILE` for greedy generation. The target model verifies each
proposed ID. On those two short mixed-placement probes, Windows and WSL
accepted two of five proposals on the raw input and four of four on the
Thinking frame. Both runs preserved all 16 target IDs. In a separate
target-only run, two sessions decoded eight steps together on each
platform. Their two prefix distributions and sixteen decode distributions
each matched the corresponding single-session replay bit for bit across
all 98,304 logits. The first lane used a five-ID prompt and the second a
twenty-ID prompt.

The resident Q4_K_M backend populated 8,128 prefix IDs and 64 forced
continuation IDs on Windows and native Ubuntu WSL. Both CUDA runs
produced identical full-vocabulary distributions at the prefix and final
positions and agreed on all 65 winners. Packed CPU and CUDA on Windows
also agreed on those winners. Their largest full-logit differences were
0.02238 at the prefix and 0.11056 after the continuation, above the
0.0001 strict qualification limit for this configuration.

## LFM3 text conversation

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

- The reader accepts little-endian single-file GGUF v3 with a 32 GiB file
  limit and a 16 MiB header limit. It validates offsets, sizes, block
  boundaries, overlaps and the shapes of individual expert slices before
  a device consumes a tensor. Trained-model coverage is specific to the
  profiles above.
- The LFM3 adapter binds F32 vectors and F32 or Q8_0 matrices.
- The established LFM3 regression profile uses 4,096 session tokens. The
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
