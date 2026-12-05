# Performance

Measure the actual execution workload and validate the generated result
before comparing speed. The included benchmark runs the same shared model
and generation path as the CLI.

## CPU reproduction

Use the pinned [LFM3-1.7B Q8_0](MODELS.md#lfm3-17b) checkpoint, a native Rust
1.95 toolchain, and an x86-64 CPU with AVX2 and F16C. Select an available
logical CPU with `--cpu`.

```sh
cargo run --release --locked --offline -p inference-core --example cpu_bench -- "/path/to/LFM3-1.7B-Q8_0.gguf" --cpu 0 --context 512 --prompts 32,128 --new-tokens 8 --repeat 9 --kernel avx2-packed
```

The benchmark constructs deterministic text with exactly the requested
token counts, uses fresh sessions without prompt-cache reuse, and writes CSV
to stdout. It reports model load, tokenization, prefill, first-token latency,
decode, resident memory, input token fingerprints, and output token IDs.

An independent local llama.cpp server can optionally be selected with
`--reference "/path/to/llama-server"`. The benchmark reference integration
was verified with b12973 (commit `59b716523`), using an offline temporary
loopback process, one compute thread, the same artifact and inputs, F32 KV,
and greedy generation. It is not needed for the native measurements or
normal inference.

## CPU measurements

Measured on 2026-12-05 using the engine source of the initial public
snapshot, on a Windows x86-64 system with an Intel Core Ultra 9 275HX and
Rust 1.95.0 GNU/LLVM. The selected backend was `avx2-packed`, with one
compute thread pinned to logical CPU 0, F32 activations and KV state, a
context capacity of 512 tokens, and eight generated IDs per sample.

Two independent serial campaigns used fresh processes, warmup, and nine
measured repetitions per populated prefix length in each campaign. The
table reports native medians with observed minimum and maximum values
in brackets. No measurement was discarded.

| Campaign | Input tokens | Prefill (ms) | TTFT (ms) | Decode (tok/s) | Peak resident (MiB) |
|---|---:|---:|---:|---:|---:|
| A | 32 | 818.6 [807.1–847.9] | 824.0 [812.1–853.4] | 11.497 [10.257–11.863] | 1814.6 |
| A | 128 | 3200.9 [3160.7–3322.9] | 3206.1 [3165.7–3328.2] | 11.552 [10.930–11.888] | 1830.5 |
| B | 32 | 796.0 [792.0–826.7] | 801.1 [797.1–831.7] | 11.878 [11.734–11.956] | 1814.2 |
| B | 128 | 3142.5 [3132.6–3166.8] | 3147.8 [3138.0–3172.0] | 11.755 [11.340–11.964] | 1830.1 |

Prefill is the model evaluation of the input prefix. TTFT starts before
session setup and ends at the first generated ID, excluding model load
and tokenization. Decode throughput counts the seven subsequent evaluations
over the first-to-last token interval, not the initial prefill. Peak resident
memory is the process working-set peak, not only tensor payload size.

All samples produced the same eight generated IDs for both populated
prefix lengths. The packed implementation also matched all 23 checked
full-logit snapshots bit for bit against the scalar implementation,
including checks crossing the LFM3 sliding window. Native Windows and Linux
executables under WSL passed the workspace correctness checks.

These measurements describe one CPU, one thread, one quantization, and
short populated contexts. They do not characterize GPU inference, other
processors, longer contexts, or general model quality. Re-measure on the
target hardware rather than extrapolating these results.

## CUDA reproduction

The CUDA build requires the native driver and the NVPTX-enabled compiler
described in the [README](../README.md). Select the explicit Q16 profile for
the following measurements. Run the two workload groups independently:

```sh
cargo run --release --locked --offline -p inference-core --example cpu_bench --features cuda -- "/path/to/LFM3-1.7B-Q8_0.gguf" --device cuda --cuda-compute q16 --cpu all --context 512 --workload short --repeat 9 --cuda-warmups 8 --cuda-idle-ms 20000
cargo run --release --locked --offline -p inference-core --example cpu_bench --features cuda -- "/path/to/LFM3-1.7B-Q8_0.gguf" --device cuda --cuda-compute q16 --cpu all --context 512 --workload sliding --repeat 9 --cuda-warmups 8 --cuda-idle-ms 20000
```

The short workloads contain 32 or 128 populated input tokens and eight
generated IDs; the sliding workloads contain 256 or 384 input tokens and
64 generated IDs. The context capacity is 512 in every case. Each sample
evaluates fresh session state with no prompt-cache reuse. A repeated
shape may reuse a captured CUDA compute schedule, not input processing
results. Eight full-shape warmups precede the nine measured repetitions.
The optional fixed idle interval precedes each engine load and each
shape warmup, outside measured intervals, to limit thermal carryover.

## CUDA measurements

Measured on 2026-12-05 on an NVIDIA GeForce RTX 5070 Ti Laptop GPU
(compute capability 12.0, driver 621.24), Windows x86-64, Intel Core
Ultra 9 275HX, native Rust 1.95.0 and Clang 22 NVPTX/PTX 8.7. The laptop
was connected to AC power in its normal Performance mode; clocks and power
limits were not overridden. Both independent campaigns used the same
LFM3-1.7B Q8_0 GGUF, explicit Q16 projection profile, eight warmups,
20-second idle intervals and nine measurements per shape. No sample was
discarded. The measured GPU temperature peaked at 76.44 °C.

| Campaign | Input tokens | New IDs | Prefill (ms) | TTFT (ms) | Decode (tok/s) | Peak resident (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| A | 32 | 8 | 8.58 [8.08–8.71] | 8.68 [8.19–8.82] | 246.67 [246.16–297.42] | 419.9 |
| A | 128 | 8 | 11.47 [10.77–11.56] | 11.55 [10.83–11.63] | 245.17 [244.90–294.72] | 419.9 |
| A | 256 | 64 | 18.88 [18.81–19.60] | 18.98 [18.91–19.71] | 244.81 [244.48–244.94] | 419.9 |
| A | 384 | 64 | 26.09 [25.85–26.39] | 26.17 [25.95–26.55] | 244.63 [244.14–244.75] | 419.9 |
| B | 32 | 8 | 8.55 [8.06–8.59] | 8.66 [8.28–8.72] | 246.59 [245.01–297.28] | 419.7 |
| B | 128 | 8 | 11.44 [10.82–11.52] | 11.56 [10.88–11.59] | 245.23 [244.74–294.48] | 419.7 |
| B | 256 | 64 | 18.83 [18.71–19.47] | 18.98 [18.84–19.60] | 244.70 [244.47–244.89] | 419.7 |
| B | 384 | 64 | 26.02 [25.85–26.34] | 26.11 [25.96–26.47] | 244.52 [244.11–244.76] | 419.7 |

Values are native medians and observed ranges; decode measures the seven
or 63 intervals between the first and last generated IDs. TTFT includes
the first ID callback, excluding load and tokenization. The host peak
resident set is the largest observed process working-set peak.

| Campaign | Workload | Model load (ms) | Model-owned CUDA peak (MiB) | Sampled GPU peak (MiB) |
|---|---|---:|---:|---:|
| A | Short | 1067.7 | 1781.8 | 1932 |
| A | Sliding | 1084.4 | 1800.9 | 1956 |
| B | Short | 1121.2 | 1781.8 | 1932 |
| B | Sliding | 1170.2 | 1800.9 | 1956 |

The owned CUDA peak counts the engine's device allocations. The sampled
GPU peak is a whole-device NVIDIA measurement under WDDM (nominal
100 ms cadence, variable realized interval), not a guaranteed
instantaneous process allocation peak. Loading measures the native
in-process model initialization, separately from inference latency.

Both CUDA profiles passed the fixed 23-snapshot full-logit checks against
the scalar backend, including sliding-window crossings. The maximum
observed absolute logit error was `8.5593e-5` in the default F32 profile and
`0.003324` in Q16; the maximum Q16 crossing difference was `0.001423`.
Both preserved the expected greedy IDs. Q16 is an explicit approximate
projection profile, not bitwise F32 or a replacement for the default.

These results describe the pinned checkpoint, tested GPU, compute profile,
populated workloads, thermal conditioning and repeated-shape execution
mode only. They do not establish performance on other models, devices,
longer contexts, cold first-use shapes, or general output quality.

## Stateful runtime verification

The trained-checkpoint verifier exercises the same library contracts as the
CLI, rather than constructing a separate inference implementation. Use the
pinned LFM3 checkpoint and the explicit profile being evaluated:

```sh
cargo run --release --locked --offline -p inference-core --example runtime_verify -- "/path/to/LFM3-1.7B-Q8_0.gguf" chat avx2-packed
cargo run --release --locked --offline -p inference-core --example runtime_verify --features cuda -- "/path/to/LFM3-1.7B-Q8_0.gguf" chat cuda-q16
cargo run --release --locked --offline -p inference-core --example runtime_verify --features cuda -- "/path/to/LFM3-1.7B-Q8_0.gguf" long-chat cuda-q16
cargo run --release --locked --offline -p inference-core --example runtime_verify --features cuda -- "/path/to/LFM3-1.7B-Q8_0.gguf" context avx2-packed cuda-f32 cuda-q16
```

`chat` checks exact conversation framing, newly evaluated input counts,
cached versus fresh token replay, streaming versus joined decoding,
seeded sampling, stopping, preflight rejection, invalidation and reset.
The supported profiles are `scalar`, `avx2-packed`, `cuda-f32`, and
`cuda-q16`. Use `context avx2-packed` without the CUDA feature for the
CPU-only long-context comparison. The scalar oracle is intentionally slow.

`context` actually evaluates 4,096 tokens in mixed prefill and decode
operations, rather than merely allocating that capacity. The fixed input
ID fingerprint is `913b5563c68bcf0d` (FNV-1a64 over little-endian IDs).
Full 128,000-logit snapshots occur at positions 1, 128, 512, 1,023,
1,024, 1,025, 2,047, 2,048, 2,049, 3,072, 4,095 and 4,096. The packed
CPU result must match the platform's fresh scalar oracle bit for bit;
CUDA F32 and Q16 must preserve the exact winner at every snapshot and
meet their existing absolute error ceilings of `1e-4` and `1e-2`.
Requests for capacity 4,097 and appends after position 4,096 fail explicitly.

The full populated-context comparison passed on Windows x86-64 and native
Linux x86-64 under WSL, using the pinned checkpoint and the same RTX 5070 Ti
Laptop GPU. All twelve winners were exact on all four profiles; packed CPU
matched each platform's scalar logits bit for bit.

| Platform | CUDA F32 maximum absolute logit error | CUDA Q16 maximum absolute logit error |
|---|---:|---:|
| Windows | 0.000043 | 0.002062 |
| Native Linux under WSL | 0.000068 | 0.002062 |

The 4,096-token LFM3 session has six global and five 256-token sliding
attention layers. Its F32 KV storage is 176 MiB on CPU (full per-layer
allocation) and 101 MiB on CUDA (bounded sliding rings); these are storage
calculations, excluding weights and scratch. The measured model-owned CUDA
peak during the full mixed-prefill/decode verifier was approximately
1,869 MiB for F32 and 1,864 MiB for Q16 on both platforms.

`long-chat` uses an actual retained conversation, with a first committed
turn of 1,347 tokens. The follow-up evaluates 24 new input tokens rather
than the full 1,371-token replay; the two paths must produce the same
generated IDs and text. A final turn fills the context including its
closing frame. A further turn is rejected without changing the transcript,
and the conversation can be reset without reloading the model.
This verification passed with packed CPU and both CUDA profiles on Windows
and native Linux under WSL. The short chat checks also passed on scalar CPU
on both platforms, including the streamed Unicode and seeded sampling cases.

The verifier reports observed phase timings, not a thermal-conditioned
throughput campaign. Raw fresh replay and cached conversation have
different post-last-token work: a conversation also retains its closing
frame. A shorter prefill is not a guarantee of lower total latency on
every GPU shape. Sampled generation reads full logits into the host
sampler; raw greedy benchmark rates are not sampled-stream rates.

## Stateful-runtime performance regression

The stateful runtime was compared with the preceding native engine at
`2369415` rebuilt from its exact Git source, on the same Windows workstation
and pinned LFM3 Q8_0 weights. Both builds used Rust 1.95 and Clang 22.
Two paired campaigns reversed engine order; each measured nine samples
per shape, for 18 samples per engine and shape. The CPU was pinned to
logical CPU 0; CUDA used the explicit Q16 profile, context 512, eight
full-shape warmups and 20-second idle intervals. The CPU also had a
20-second idle interval before each engine load. No sample was discarded.

The predeclared regression gate required identical input fingerprints and
generated IDs, unchanged model-owned CUDA allocations, pooled median
prefill and TTFT no more than 5% slower, and decode rate no more than 5%
lower. All gates passed; the CUDA IDs also matched the sealed earlier
benchmark. This was a native before/after comparison, not a new external
runtime comparison.

| Profile | Populated input | Prefill ms, previous / current | TTFT ms, previous / current | Decode tok/s, previous / current |
|---|---:|---:|---:|---:|
| CPU packed | 32 | 789.43 / 782.51 | 794.25 / 787.41 | 12.90 / 12.97 |
| CPU packed | 128 | 3077.22 / 3052.45 | 3082.16 / 3057.43 | 12.59 / 12.79 |
| CUDA Q16 | 32 | 8.11 / 8.12 | 8.16 / 8.21 | 269.57 / 261.78 |
| CUDA Q16 | 128 | 11.42 / 11.43 | 11.50 / 11.49 | 245.30 / 245.32 |
| CUDA Q16 | 256 | 18.77 / 18.76 | 18.81 / 18.84 | 244.96 / 244.97 |
| CUDA Q16 | 384 | 25.88 / 25.88 | 25.94 / 26.00 | 244.72 / 244.68 |

The largest pooled latency increase was 0.64%; the largest decode-rate
decrease was 2.89%, on the short 32-token workload. Peak host resident
memory was 1,831.4 / 1,829.8 MiB on CPU and 419.6 / 419.7 MiB on CUDA.
Model-owned CUDA peaks were unchanged at 1,781.8 MiB for the short shapes
and 1,800.9 MiB for the sliding shapes.

## Longer-context CUDA workload

On the same RTX 5070 Ti Laptop GPU and driver, a separate native Q16 run
used capacity 4,096, 64 generated IDs, eight full-shape warmups, nine
samples per shape and 20-second idle intervals:

```sh
cargo run --release --locked --offline -p inference-core --example cpu_bench --features cuda -- "/path/to/LFM3-1.7B-Q8_0.gguf" --device cuda --cuda-compute q16 --cpu all --context 4096 --prompts 1024,3072,4032 --new-tokens 64 --repeat 9 --cuda-warmups 8 --cuda-idle-ms 20000
```

| Populated input | Prefill ms | TTFT ms | Decode tok/s |
|---:|---:|---:|---:|
| 1,024 | 76.55 [75.61–78.58] | 76.63 [75.70–78.67] | 269.36 [242.25–290.03] |
| 3,072 | 283.41 [281.93–284.26] | 283.59 [282.15–284.36] | 234.89 [234.35–235.25] |
| 4,032 | 404.87 [403.33–406.43] | 404.96 [403.42–406.52] | 233.10 [232.68–233.29] |

Values are medians and observed ranges. Every sample retained its shape's
exact generated IDs. The model-owned peak was 1,895.4 MiB and host peak
420.0 MiB. The GPU sampler observed a maximum of 82.81 °C over the complete
regression, long-context and conversation campaigns; system power settings
were not overridden. These raw greedy measurements do not time chat framing,
sampling, or committing the final conversation frame.

In three separate Q16 `long-chat` runs with 20 seconds of idle before each
load, the cached follow-up used 24 newly evaluated tokens versus 1,371
in a fresh raw replay, with exact matching reply IDs (`Plum`). Median
prefill was 26.1 / 180.5 ms (cached / fresh), and median request time was
56.9 / 190.1 ms, including the cached conversation's retained closing
frame. Each run then filled all 4,096 committed positions and passed
rejection and reset. This is a fixed long-prefix cache-reuse workload,
not a universal chatbot quality or latency claim.

## Local API regression

The local API candidate retained the preceding native numerical and
performance gates against the pinned checkpoint. The two native paired
campaigns were repeated against freshly rebuilt `713dad9` on the same
Windows CPU/GPU and toolchain. All 216 observations retained identical input
fingerprints and output IDs. The worst pooled median latency increase was
2.36%, the worst decode-rate decrease 4.32%, and model-owned CUDA allocation
was unchanged. The original 5% limits were unchanged.

On each platform, fresh short and crossing verification produced all 92
previously archived full-logit dumps bit for bit (23 each for scalar, packed,
CUDA F32 and CUDA Q16), with exact winners and unchanged numerical ceilings.
The packed and two CUDA profiles also repeated all 12 populated 4,096-token
checkpoints each with exactly matching platform-specific fingerprints and
winners. `runtime_verify context-fingerprints` reproduces these receipts;
the original `context` mode remains the fresh full scalar comparison.

A separate native Q16 repeat of the previous 4,096-capacity raw workload
used nine samples per shape, eight warmups, and 20-second idle intervals.
The generated IDs and input fingerprints matched the prior archived run.

| Populated input | Median prefill ms | Median TTFT ms | Median decode tok/s |
|---:|---:|---:|---:|
| 1,024 | 75.27 | 75.46 | 256.82 |
| 3,072 | 282.06 | 282.15 | 235.35 |
| 4,032 | 403.24 | 403.32 | 233.48 |

The model-owned peak was unchanged at 1,895.4 MiB for this long workload.

## Local API overhead

Use the pinned checkpoint and the matched direct/API benchmark:

```sh
cargo run --release --locked --offline -p inference-cli --example api_bench --features cuda -- "/path/to/LFM3-1.7B-Q8_0.gguf" --profile cuda-q16 --mode responses --context 4096 --prompt-tokens 3072 --output-tokens 64 --warmups 8 --pairs 9
```

The benchmark loads one model, executes direct and real loopback requests
sequentially, alternates their order, and checks each matched result. It times
from request start to the first visible UTF-8 chunk and to the final committed
result; the API time includes TCP connection setup, request JSON and SSE.
Model load is excluded. For `responses`, fresh conversation setup is timed
on both paths. For `cached`, native session creation and the matching first
turn are outside the measured follow-up. Text, usage and stop states must
match exactly, with exact token IDs also checked for native sessions. The
standard Responses contract does not expose token IDs.

Measured on 2026-12-05 with Rust 1.95 and the hardware listed above, on
Windows and native WSL Linux. Each shape retained nine measured pairs and
three CPU or eight CUDA warmup pairs, with 20-second idle intervals between
workload loads. Framed input is newly evaluated; cached refers to the
already committed prefix. The visible rate is `(output IDs - 1)` divided by
the interval between the first and last visible text chunks, not internal
GPU decode timing. Values are measured medians. The TTFT delta is the median
within-pair API-minus-direct first-visible latency.

| Platform | Profile / mode | New / cached / output IDs | Request ms direct / API | Visible rate direct / API | TTFT delta ms |
|---|---|---:|---:|---:|---:|
| Windows | CPU packed / Responses | 78 / 0 / 8 | 2,736.3 / 2,774.4 | 13.59 / 13.45 | 37.57 |
| Windows | CPU packed / cached | 35 / 154 / 8 | 1,824.7 / 1,831.9 | 13.43 / 13.43 | 5.55 |
| Windows | CUDA F32 / Responses | 78 / 0 / 64 | 329.9 / 331.4 | 248.79 / 247.85 | 0.54 |
| Windows | CUDA Q16 / Responses | 78 / 0 / 64 | 271.5 / 272.9 | 295.14 / 294.04 | 0.48 |
| Windows | CUDA Q16 / long Responses | 3,092 / 0 / 64 | 616.1 / 618.4 | 235.68 / 234.79 | 0.71 |
| Windows | CUDA Q16 / cached | 35 / 1,101 / 64 | 310.3 / 311.6 | 241.72 / 240.86 | 0.40 |
| WSL Linux | CPU packed / Responses | 78 / 0 / 8 | 2,745.3 / 2,814.7 | 13.17 / 13.11 | 19.98 |
| WSL Linux | CPU packed / cached | 35 / 154 / 8 | 1,879.9 / 1,853.8 | 13.03 / 13.03 | -38.44 |
| WSL Linux | CUDA F32 / Responses | 78 / 0 / 64 | 333.1 / 335.0 | 245.89 / 245.39 | 0.95 |
| WSL Linux | CUDA Q16 / Responses | 78 / 0 / 64 | 274.6 / 275.9 | 291.10 / 290.78 | 0.83 |
| WSL Linux | CUDA Q16 / long Responses | 3,092 / 0 / 64 | 617.7 / 619.8 | 233.25 / 233.27 | 1.94 |
| WSL Linux | CUDA Q16 / cached | 35 / 1,101 / 64 | 293.1 / 285.1 | 258.21 / 267.43 | 1.01 |

All measured shapes passed deterministic parity and the predeclared 5%
elapsed/rate bounds. Across the CUDA shapes, median request overhead was
at most 0.57%, visible-rate decrease at most 0.38%, and measured paired
first-visible overhead 0.40–1.94 ms. Across all shapes the largest request
increase was 2.53% and the largest visible-rate decrease 1.04%. Negative
paired differences reflect observed timing variability, not faster HTTP
inference. The long Q16 Responses workload peaked at 1,895.4 MiB model-owned
CUDA allocation; the matched cached benchmark had two live workspaces and
peaked at 2,037.9 MiB on both platforms, not two copies of the weights.

Separate real API correctness checks compared native session requests to
direct conversations and the CLI on CPU packed, CUDA F32 and Q16, on both
platforms. Native HTTP long sessions on both CUDA profiles retained 1,347
tokens, evaluated only 24 new input tokens on the next turn, and filled all
4,096 committed positions with exact direct reply IDs and explicit rejection,
reset and release. See [Local API](API.md) for the client-facing scope.
