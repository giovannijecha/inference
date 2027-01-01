# Performance history (pre-0.1.0 archive)

> **Historical archive.** Everything below this note was measured on
> development builds that predate the 0.1.0 source release. It is kept
> verbatim as numerical evidence and is **not** a 0.1.0 benchmark result.
>
> - Numbers describe the cited commit, artifact, workload, hardware, driver,
>   clocks and power state only. Do not compare them with a current build
>   or quote them as current release performance.
> - Commands, flags, profile names (for example `q16`, `cuda-q16`), serving
>   options (`--speculation`, `--host-cache-mib`, `--draft`, `--mtp-depth` on
>   the server) and mode names belong to the build that was measured. Phrases
>   such as "current builds" or "current" refer to the build current *when the
>   section was written*, not to 0.1.0. Several of these interfaces were
>   retired; 0.1.0 `inference serve` reads JSONC settings only and has no
>   speculation option.
> - Verification counts (for example test totals) describe those commits and
>   were not transferred to 0.1.0.
>
> For the current measurement guide and 0.1.0 scope, read
> [Performance](PERFORMANCE.md). For the current interfaces, read
> [Control](CONTROL.md), [HTTP API](API.md), [Models](MODELS.md) and the
> [development tools](../tools/README.md).

## Historical pre-0.1.0 verification scope

The measurements below predate the current 0.1.0 development candidate and are
retained as historical pre-0.1.0 reference records rather than 0.1.0 release
benchmarks. The entries below describe native release builds on an Intel Core Ultra 9
275HX laptop with 32 GiB of RAM and a 12 GiB GeForce RTX 5070 Ti Laptop GPU.
The Linux runs used Ubuntu under WSL with 16 GiB assigned to the guest.
The compute profile was `balanced`. Results are specific to these artifacts,
input IDs, output lengths and power conditions.

### Warm model, fresh prompt

The [paired harness](../tools/README.md#paired-measurements) ran one native
sequence at a time with 4,096 populated input tokens, capacity 4,608 and
no prefix hit. Model load and a disjoint warm-up were outside the timer.
Each row reports the median and range of ten native bursts under Linux.
Every burst reproduced the model's sealed IDs. GPU memory clock samples
stayed at 14,001 MHz throughout each burst. These are short, direct engine
measurements. They exclude HTTP overhead and do not establish sustained
service throughput.

| Model | Output IDs | Time to first ID (ms) | Decode after first ID (tokens/s) | Output including prefill (tokens/s) |
| --- | ---: | ---: | ---: | ---: |
| LFM3-1.7B Q8_0 | 64 | 284.85 [283.51–287.30] | 269.75 [260.68–270.17] | 123.50 [120.99–123.64] |
| Nanbeige4.3-3B Q4_K_M | 32 | 1,211.95 [1,208.16–1,232.57] | 79.83 [79.53–80.06] | 19.99 [19.72–20.04] |

### Restored context and correctness

LFM3 with capacity 131,072 restored 130,544 of 130,560 prompt IDs from
SSD on Linux. For 64 generated IDs, the median decode rate after the first
ID was 38.88 [36.67–38.98] tokens/s across ten runs at 14,001 MHz. This
excludes SSD restore time. With capacity 262,144 and 261,616 of 261,632
IDs restored, the corresponding median was 20.86 [20.77–20.91] tokens/s.

A separate Windows Qwen4 UD-IQ3_XXS check used capacity 1,048,576 and
1,024,052 input IDs. Cold prefill of the first 1,024,048 took 1,083 seconds.
A new process restored that prefix and generated all three requested codes
in order. This was one retrieval check. Clock transitions prevented
qualification of a matched Windows timing series.

On Linux, all four pinned models replayed eight full-vocabulary rows each,
including a fresh-process check of the 1,024-token SSD prefix. A separate
daytime service run handled 7,200 requests across three APIs, including
720 deliberate mid-stream disconnects and 12 planned restarts. The service
run used a 2,048-token context and measured reliability only.

## Historical measurements

The following sections describe earlier builds. Historical workload options,
startup commands and verification counts refer to the cited revisions. See
[Control](CONTROL.md) for the current interface.

## Packed CPU independent decode

Two retained LFM3 Q8_0 sessions were submitted together to the same native
release build with `max-active=2`, in batch-1 / batch-2 / batch-2 / batch-1
order. Each turn had 133 framed input IDs and a 64-ID output budget. Both
lanes completed with identical generated ID arrays, text, length stop and
usage in all four arms. Batch 2 observed real two-lane decode in `/health`.
The elapsed measure includes both complete API responses.

| Platform | Batch 1 median burst | Batch 2 median burst | Ratio |
|---|---:|---:|---:|
| Windows | 4.655 s | 3.170 s | 1.469x |
| Native Ubuntu WSL | 4.988 s | 3.239 s | 1.540x |

The two-lane shared reservation added 1,024,000 bytes for joint vocabulary
buffers. A separate direct-kernel test populated two independent sessions
at capacity 16,384 with 16,320 and 16,319 input IDs. The 64 full-logit
decode steps per lane matched serial evaluation bit for bit on both
platforms; the median decode ratios were 1.455x and 1.434x respectively.
These are small within-engine diagnostics, not a final serving campaign,
complete long-context API verification, or a comparison with another engine.

## Experimental strict long-context attention *(historical — commit `895dfc2`)*

> **Historical note**: Measured on commit `895dfc2` with a test-only F32 CUDA
> attention probe removed in a later cleanup. Retained as historical numerical
> evidence only.

A test-only F32 CUDA attention candidate was evaluated against a packed
CPU anchor from the pinned LFM3 Q8_0 checkpoint. The CPU reference
populated 65,472 input IDs and 64 prescribed continuation IDs. Its
intermediate 32,704-position vocabulary vector matched the earlier
32K CPU anchor bit for bit.

On Windows and native Ubuntu WSL, the CUDA candidate populated the same
65,536 positions, matched all 65 next-token winners, and produced
bitwise identical 128,000-logit vectors between platforms at both the
prefix and final positions. Maximum absolute differences from the CPU
anchor were 0.0000162125 and 0.0000181198, with zero logits exceeding
the 0.0001 F32 threshold. Sampled whole-device peaks were 3,616 and
3,632 MiB; test wall times were 200.10 and 247.86 seconds respectively.

This candidate is not selected by the release runtime. These are trained
numerical and memory probes, not the paired throughput, Q16, or concurrent
serving qualification of a 64K production profile.

## CPU reproduction

The 4,096-token regression and service measurements below describe the
preceding sealed engine checkpoint unless a later development diagnostic
is explicitly identified. They remain regression targets, not an assertion
that every current experimental configuration has passed those gates.

Use the pinned [LFM3-1.7B Q8_0](MODELS.md#lfm3-17b) checkpoint, a native Rust
1.95 toolchain, and an x86-64 CPU with AVX2 and F16C. Select an available
logical CPU with `--cpu`.

```sh
cargo run --release --locked --offline -p inference-tools --bin cpu_bench -- "/path/to/LFM3-1.7B-Q8_0.gguf" --cpu 0 --context 512 --prompts 32,128 --new-tokens 8 --repeat 9 --kernel avx2-packed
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
described in the [README](../README.md). Current builds support the explicit
`f32` (`strict`) and `balanced` CUDA compute profiles (`q16` was retired after
`balanced` superseded it in both speed and model coverage):

```sh
cargo run --release --locked --offline -p inference-tools --bin cpu_bench --features cuda -- "/path/to/LFM3-1.7B-Q8_0.gguf" --device cuda --cuda-compute balanced --cpu all --context 512 --workload short --repeat 9 --cuda-warmups 8 --cuda-idle-ms 20000
cargo run --release --locked --offline -p inference-tools --bin cpu_bench --features cuda -- "/path/to/LFM3-1.7B-Q8_0.gguf" --device cuda --cuda-compute balanced --cpu all --context 512 --workload sliding --repeat 9 --cuda-warmups 8 --cuda-idle-ms 20000
```

The short workloads contain 32 or 128 populated input tokens and eight
generated IDs; the sliding workloads contain 256 or 384 input tokens and
64 generated IDs. The context capacity is 512 in every case. Each sample
evaluates fresh session state with no prompt-cache reuse. A repeated
shape may reuse a captured CUDA compute schedule, not input processing
results. Eight full-shape warmups precede the nine measured repetitions.
The optional fixed idle interval precedes each engine load and each
shape warmup, outside measured intervals, to limit thermal carryover.

## CUDA measurements *(historical Q16 baseline — commit `28cd743`)*

> **Historical note**: The Q16 results below were measured on commit `28cd743`
> (2026-12-05). The legacy `Q16` profile was subsequently superseded and
> retired in favor of `balanced`; these tables are retained as historical
> regression evidence.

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
cargo run --release --locked --offline -p inference-tools --bin runtime_verify -- "/path/to/LFM3-1.7B-Q8_0.gguf" chat avx2-packed
cargo run --release --locked --offline -p inference-tools --bin runtime_verify --features cuda -- "/path/to/LFM3-1.7B-Q8_0.gguf" chat cuda-balanced
cargo run --release --locked --offline -p inference-tools --bin runtime_verify --features cuda -- "/path/to/LFM3-1.7B-Q8_0.gguf" long-chat cuda-balanced
cargo run --release --locked --offline -p inference-tools --bin runtime_verify --features cuda -- "/path/to/LFM3-1.7B-Q8_0.gguf" context avx2-packed cuda-f32 cuda-balanced
```

`chat` checks exact conversation framing, newly evaluated input counts,
cached versus fresh token replay, streaming versus joined decoding,
seeded sampling, stopping, preflight rejection, invalidation and reset.
The supported profiles are `scalar`, `avx2-packed`, `cuda-f32`, and
`cuda-balanced` (the historical table below reports `cuda-q16` as measured
on commit `713dad9` before `Q16` was retired). Use `context avx2-packed`
without the CUDA feature for the CPU-only long-context comparison. The scalar
oracle is intentionally slow.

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

## Stateful-runtime performance regression *(historical Q16 — commit `713dad9`)*

The stateful runtime at commit `713dad9` was compared with the preceding native
engine at `2369415` rebuilt from its exact Git source, on the same Windows
workstation and pinned LFM3 Q8_0 weights. Both builds used Rust 1.95 and Clang
22. Two paired campaigns reversed engine order; each measured nine samples per
shape, for 18 samples per engine and shape. The CPU was pinned to logical CPU
0; CUDA used the historical Q16 profile (later retired), context 512,
eight full-shape warmups and 20-second idle intervals. The CPU also had a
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

## Longer-context CUDA workload *(historical Q16 — commit `713dad9`)*

On the same RTX 5070 Ti Laptop GPU and driver, a separate native Q16 run on
commit `713dad9` (before `Q16` was retired in favor of `balanced`) used
capacity 4,096, 64 generated IDs, eight full-shape warmups, nine samples per
shape and 20-second idle intervals. On current builds, run the equivalent
long-context workload with `--cuda-compute balanced`:

```sh
cargo run --release --locked --offline -p inference-tools --bin cpu_bench --features cuda -- "/path/to/LFM3-1.7B-Q8_0.gguf" --device cuda --cuda-compute balanced --cpu all --context 4096 --prompts 1024,3072,4032 --new-tokens 64 --repeat 9 --cuda-warmups 8 --cuda-idle-ms 20000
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

## Local API regression *(historical Q16 — commit `136cb74`)*

The local API candidate at commit `136cb74` retained the preceding native numerical and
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

## Local API overhead *(historical Q16 — commit `136cb74`)*

Use the pinned checkpoint and the matched direct/API benchmark (the historical
tables below were measured on commit `136cb74` before `Q16` was retired and
`inference-server` was extracted):

```sh
cargo run --release --locked --offline -p inference-tools --bin api_bench --features cuda -- "/path/to/LFM3-1.7B-Q8_0.gguf" --profile cuda-balanced --mode responses --context 4096 --prompt-tokens 3072 --output-tokens 64 --warmups 8 --pairs 9
```

The benchmark loads one model, executes direct and real loopback requests
sequentially, alternates their order, and checks each matched result. It times
from request start to the first visible UTF-8 chunk and to the final committed
result; the API time includes TCP connection setup, request JSON and SSE.
Model load is excluded. For `responses`, fresh conversation setup is timed
on both paths. For `cached` (the historical `136cb74` mode name; current
`api_bench` uses `--mode history`), native session creation and the matching first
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

## Multicore CPU scaling

The scalability work retains the pinned LFM3-1.7B Q8_0 artifact and the
scalar accumulation order of packed AVX2. On the measured Core Ultra 9
275HX, the packed Q8 projection dominated short prefill and decode; at
longer prefixes attention became a substantial part of prefill. The
persistent team distributes independent output-row groups and, at longer
contexts, independent attention work. Projection input preparation is
shared, not duplicated per worker.

The short one-thread intrusive profile attributed roughly 94–98% of model
evaluation time to Q8 projections. With the first eight-P-core candidate
and 1,024 populated inputs, the prefill timing build observed approximately
4.46 s in Q8 projection and 4.08 s in attention out of 9.20 s total.
That motivated parallel independent attention work as a separate
experiment. A read-bandwidth proxy also saturated before all cores
were active; neither its bandwidth nor the timing-build durations are
production throughput measurements.

Select the compute budget explicitly. For example, the measured Windows
all-core configuration and the selected WSL guest configuration:

```sh
cargo run --release --locked --offline -p inference-tools --bin cpu_bench -- "/path/to/LFM3-1.7B-Q8_0.gguf" --context 512 --prompts 32,128 --new-tokens 8 --repeat 9 --kernel avx2-packed --threads 24 --affinity 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23
cargo run --release --locked --offline -p inference-tools --bin cpu_bench -- "/path/to/LFM3-1.7B-Q8_0.gguf" --context 512 --prompts 32,128 --new-tokens 8 --repeat 9 --kernel avx2-packed --threads 16 --affinity 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
```

Use logical CPU IDs valid for the target process. The one-thread reference
command above uses `--cpu 0`; the compute budget includes the caller.
The Windows IDs of the eight measured performance cores were
`0,1,10,11,12,13,22,23`; the eight-efficiency-core experiment used
`2,3,4,5,6,7,8,9`. WSL logical IDs denote guest vCPUs, not a verified
mapping to the host's P- and E-cores.

A five-repeat scaling sweep (development measurements, medians) showed
why core count alone is not a tuning policy. The Windows sweep preceded
the final inlining of the shared attention primitive; the final selected
profiles were then separately remeasured.

| Platform / compute profile | Prefill 32 / 128 (ms) | Decode 32 / 128 (IDs/s) |
|---|---:|---:|
| Windows, 1 | 774.8 / 3045.3 | 14.01 / 13.77 |
| Windows, 2 P | 440.3 / 1933.6 | 19.97 / 19.77 |
| Windows, 4 P | 242.7 / 1100.2 | 26.99 / 26.27 |
| Windows, 8 P | 198.1 / 798.2 | 28.81 / 28.97 |
| Windows, 8 E | 352.9 / 1264.6 | 27.11 / 26.55 |
| Windows, 16 mixed | 202.8 / 750.2 | 33.65 / 31.29 |
| Windows, 24 | 169.5 / 648.6 | 34.94 / 31.93 |
| Windows, 8 unbound | 210.2 / 889.4 | 31.26 / 29.96 |
| WSL Linux, 1 | 866.5 / 3239.6 | 13.04 / 13.14 |
| WSL Linux, 2 | 431.0 / 1748.4 | 18.42 / 18.04 |
| WSL Linux, 4 | 246.5 / 1025.0 | 24.40 / 23.74 |
| WSL Linux, 8 | 159.9 / 710.4 | 28.82 / 26.86 |
| WSL Linux, 16 | 175.4 / 711.1 | 30.52 / 29.31 |
| WSL Linux, 24 | 162.1 / 749.0 | 32.95 / 29.02 |
| WSL Linux, 8 unbound | 163.7 / 758.0 | 28.76 / 27.59 |

The final paired gate used fresh baseline and candidate processes,
two reversed-order campaigns of nine measured runs per shape, exact input
fingerprints and output IDs, and the previously published source
`136cb74` with one thread on CPU 0 as the baseline. Values below are
pooled medians, with the same 512 capacity and eight generated IDs:

| Platform / selected team | Input | Prefill baseline → team (ms) | TTFT baseline → team (ms) | Decode baseline → team (IDs/s) | Prefill / decode gain |
|---|---:|---:|---:|---:|---:|
| Windows / 24 | 32 | 752.77 → 157.19 | 757.54 → 162.20 | 14.20 → 35.85 | 4.79x / 2.52x |
| Windows / 24 | 128 | 2969.22 → 634.66 | 2974.10 → 639.72 | 13.95 → 32.61 | 4.68x / 2.34x |
| WSL Linux / 16 | 32 | 806.01 → 171.39 | 808.88 → 174.40 | 13.15 → 30.90 | 4.70x / 2.35x |
| WSL Linux / 16 | 128 | 3134.04 → 689.68 | 3136.80 → 692.55 | 13.02 → 29.30 | 4.54x / 2.25x |

The final one-thread regression was measured separately using the same
reversed-order method. Candidate/baseline prefill ratios at 32 and 128
were 1.010 / 0.993 on Windows and 0.950 / 0.995 on WSL Linux; decode-rate
ratios were 0.993 / 1.003 and 0.981 / 1.001, respectively. Both passed
the 5% bounds. An earlier Windows campaign narrowly missed the short
decode bound, prompting the final attention inlining and a complete
repeat, not removal of individual measurements.

Numerical verification compared 23 short/window full-logit snapshots per
tested packed configuration and 12 populated-4,096 checkpoints to the
platform scalar oracle. All tested team counts preserved bitwise equality
and greedy IDs: seven configurations on Windows and six on WSL Linux.
The chosen Windows team was also rechecked after the attention inlining.
The long-context experiments used the same artifact and actual populated
3,072-token prefixes with 64 generated IDs; no configured-capacity-only
speed claim is implied.

In WSL Linux, three sustained 3,072/64 runs on the final 16-thread
configuration had median prefill of 18.72 s versus 114.60 s on the
fresh one-thread baseline, and decode of 27.51 versus 9.52 IDs/s.
Peak resident memory was 2.086 versus 2.084 GiB. A five-repeat
128-input/128-output experiment similarly reached 29.19 versus 12.94
IDs/s. All generated IDs matched the baseline. The Windows development
run with 24 threads had 17.26 s prefill and 30.13 IDs/s at the 3,072/64
shape versus 104.99 s and 10.17 IDs/s on the archived matching baseline.

## Independent CUDA decode cohorts *(historical Q16/F32 — commit `deac8ff`)*

The cohort benchmark prefills independent sessions on one loaded model,
then advances every lane with either one ordinary decode evaluation per
lane or one true cross-sequence decode evaluation. It does not count
causal-tile prefill as request batching. The historical tables below were
measured on commit `deac8ff` (before `Q16` was retired); on current builds use
`cuda-balanced` or `cuda-f32`:

```sh
cargo run --release --locked --offline -p inference-tools --features cuda --bin runtime_verify -- "/path/to/LFM3-1.7B-Q8_0.gguf" batch cuda-balanced 9 2 forward
cargo run --release --locked --offline -p inference-tools --features cuda --bin runtime_verify -- "/path/to/LFM3-1.7B-Q8_0.gguf" batch cuda-f32 9 2 forward
```

Use the same pinned artifact and a CUDA-enabled release build without
intrusive timing features. The fixed raw prefixes alternate 128/384
tokens at capacity 512 (short) and 3,072/4,032 at capacity 4,096 (long).
The first ID comes from prefill; each lane then evaluates 63 decode
steps to produce 64 IDs in total. Each shape has two warmup pairs and
nine measured pairs with alternating serial/cohort order. The single-lane
case covers each of the four prefix lengths separately; its median
paired speedups range from 0.995x to 1.080x across platforms and profiles.
Both modes use the original one-lane path in that case, not a new
approximate path.

The table reports aggregate decode-only medians in IDs/s, including the
first decode step and its setup. Speedup is the median paired time ratio,
not necessarily the ratio of the two pooled medians.

| Platform / profile | Lanes | Short serial → cohort | Long serial → cohort |
|---|---:|---:|---:|
| Windows Q16 | 2 | 217.7 → 245.7 (1.14x) | 210.4 → 236.9 (1.13x) |
| Windows Q16 | 4 | 222.6 → 493.5 (2.23x) | 234.6 → 508.3 (2.17x) |
| Windows Q16 | 8 | 221.4 → 919.3 (4.20x) | 234.4 → 886.9 (3.87x) |
| WSL Linux Q16 | 2 | 240.3 → 279.1 (1.16x) | 226.2 → 255.9 (1.13x) |
| WSL Linux Q16 | 4 | 253.2 → 549.7 (2.17x) | 228.1 → 471.3 (2.06x) |
| WSL Linux Q16 | 8 | 248.1 → 1035.3 (4.30x) | 228.7 → 841.4 (3.67x) |
| Windows F32 | 2 | 213.1 → 449.1 (2.10x) | 200.6 → 364.0 (1.79x) |
| Windows F32 | 4 | 224.1 → 625.9 (2.78x) | 215.9 → 531.4 (2.51x) |
| Windows F32 | 8 | 223.7 → 464.9 (2.08x) | 212.2 → 414.7 (1.96x) |
| WSL Linux F32 | 2 | 208.2 → 379.9 (1.80x) | 196.4 → 351.2 (1.78x) |
| WSL Linux F32 | 4 | 204.6 → 512.9 (2.55x) | 202.2 → 467.5 (2.30x) |
| WSL Linux F32 | 8 | 209.2 → 429.3 (2.04x) | 202.8 → 388.1 (1.93x) |

The measured core throughput choices are eight lanes for Q16 and four
for F32. The F32 eight-lane path is not the fastest simply because its
batch is larger. Four Q16 lanes also exceed the 1.5x target at both
contexts and on both platforms. Removing the first-step setup from
the timing gives the steady 62-step measurement:

| Platform / selected profile | Short median [min–max] IDs/s | Long median [min–max] IDs/s |
|---|---:|---:|
| Windows Q16 / 8 | 922.2 [907.3–967.5] | 889.1 [871.0–913.3] |
| WSL Linux Q16 / 8 | 1039.7 [966.8–1118.6] | 844.0 [834.8–850.4] |
| Windows F32 / 4 | 627.3 [601.8–639.1] | 531.9 [518.0–542.4] |
| WSL Linux F32 / 4 | 514.1 [506.4–530.9] | 467.9 [459.4–480.6] |

For those configurations, the per-lane mean steady ID interval was
8.67/9.00 ms (short/long) for Windows Q16, 7.69/9.48 ms for WSL Q16,
6.38/7.52 ms for Windows F32, and 7.78/8.55 ms for WSL F32 (medians
over lanes). The measured time from a lane's prefill start to its last
ID also includes subsequent independent prefills and waiting for the
other lanes. This explains the observed lane variability rather than
claiming identical completion latency for every lane:

| Platform / selected profile | Short median [min–max] ms | Long median [min–max] ms |
|---|---:|---:|
| Windows Q16 / 8 | 688.0 [564.4–817.6] | 2398.9 [1009.3–3928.0] |
| WSL Linux Q16 / 8 | 613.1 [493.9–735.0] | 2742.2 [1136.7–4363.9] |
| Windows F32 / 4 | 569.1 [485.6–653.9] | 3046.5 [1610.5–4506.1] |
| WSL Linux F32 / 4 | 687.2 [584.0–784.3] | 3413.3 [1780.9–5118.3] |

All measured serial/cohort comparisons matched complete 64-ID sequences.
The 576 measured lane sequences per profile, including both modes and
all repetitions, also matched across Windows and WSL Linux exactly.
Separate seeded conversation checks matched the isolated profile,
including lane completion/removal, EOS, budget and joining behavior.
The fixed full-logit checks covered mixed capacities and positions,
wrap, graph reuse and the 4,096 ceiling, with unchanged F32/Q16
tolerances. Approximate cross-profile equivalence is not claimed.

At completed long-cohort trials, the observed maximum model-owned
device storage was 2,050.3/2,337.1/2,910.7 MiB (Q16 at B2/B4/B8) and
1,995.5/2,219.5/2,667.5 MiB (F32). These figures include retained graph
and scratch caches from earlier shapes, not just incremental per-lane
KV. The cumulative owned peaks for the full verification/benchmark
process were 4,048.7 MiB and 3,554.4 MiB, respectively, on both
platforms. Externally sampled whole-device VRAM peaked at 4,276/4,286
MiB for Q16 (Windows/WSL), and 3,748/3,770 MiB for F32, with median
sampled utilization of 99%. Peak host RSS was about 421/415 MiB for
Q16 and 420/415 MiB for F32. The GPU reported at least 8,066 MiB free
at completed trial boundaries. Sampled peak GPU temperatures during
the complete campaigns ranged from about 89.5 to 92.8 C.
These measurements are scoped to the
tested one-GPU checkpoint and do not establish larger-model capacity
or world-leading kernel performance.

### Single-sequence CUDA regression

The original `136cb74` and candidate release binaries were compared
on the ten fixed per-profile shapes (Q16 short, sliding and long;
F32 short and long), with two opposite-order campaigns, nine
measured repetitions per shape, eight full shape warmups and the
existing 20-second idle intervals. Every compared input fingerprint,
output ID sequence and model-owned peak allocation matched.

The first pooled campaigns missed the 5% performance gate on Windows
Q16 input 32, WSL Q16 input 128 and WSL F32 input 32. Additional
complete opposite-order short campaigns retained every measurement.
Windows telemetry established two memory-clock states, 14,301 and
11,301 MHz, corresponding to approximately 297 and 247 IDs/s on
*either* build at the 32-input Q16 shape. A further Windows campaign
reversed the order of the same 128/32 input lengths for both builds.
No clock or power settings were changed. The final pooled gate uses
54 samples per variant for Windows Q16 short, 36 for WSL Q16 and F32
short, and 18 for the other shapes; zero measured samples were
discarded.

| Initially missed shape | Final prefill ratio | Final TTFT ratio | Final decode-rate ratio | Final elapsed ratio |
|---|---:|---:|---:|---:|
| Windows Q16 / 32 | 1.0006 | 1.0058 | 0.9949 | 1.0047 |
| WSL Linux Q16 / 128 | 1.0017 | 1.0017 | 0.9981 | 1.0012 |
| WSL Linux F32 / 32 | 1.0005 | 0.9969 | 1.0003 | 0.9991 |

All ten final shapes on both platforms passed the 5% prefill,
TTFT, decode-rate and first-to-last completion bounds and the
unchanged owned-allocation gate. Elapsed is TTFT plus subsequent
decode duration. Apparent improvements at some short shapes reflect
different observed clock-state distributions and are not claimed
as intrinsic single-sequence optimizations.

## Concurrent service workloads *(historical Q16/F32/CPU — commit `deac8ff`)*

The mixed-request benchmark drives an actual independently started
loopback CLI server. It checks each response against isolated execution
of the same request, including native IDs where the protocol exposes them,
and compares the same deterministic fixtures across configurations.
Aggregate throughput measures the completed output IDs of the entire
burst, including prefill and scheduling; it is not decode-only throughput.
TTFT is from the client's request start to its first visible UTF-8 chunk.
The historical tables below were measured on commit `deac8ff` (comparing
against a separately built `136cb74` CLI on the retired `cuda-q16` profile).
On current builds, build the `inference` CLI binary and `inference-tools`'
`api_bench` binary and run with `--profile cuda-balanced` or `--profile cuda-f32`:

```sh
cargo build --release --locked --offline -p inference-control -p inference-tools --features cuda --bin inference --bin api_bench
target/release/api_bench "/path/to/LFM3-1.7B-Q8_0.gguf" --concurrent --binary target/release/inference --profile cuda-balanced --mode responses --context 4096 --parallel 4 --bursts 50 --warmup-bursts 3 --arrival staggered --oracle once --serve-option --max-active=4 --serve-option --max-batch=4 --serve-option --max-pending=16
```

Use the platform's executable suffix and valid paths, and use quantum
1,024 for the measured WSL Linux configuration. For this primary Q16
workload, two long requests arrive at the start of each burst and two
short requests arrive 10 ms later. Their actual framed inputs were
3,096 and 82 tokens; every response produced 64 IDs. The model and
4,096-token capacity are identical across the comparison.

The scheduling choice trades throughput against the time until short
requests can enter compute. A quantum is a cooperative yield interval,
not a new CUDA prefill kernel: it may span multiple native causal tiles.
The following exploratory results have only 10 or 14 short requests
per configuration, so they report medians, not p95:

| Platform | Prefill quantum | Verified IDs/s | Short median TTFT (ms) |
|---|---:|---:|---:|
| Windows | 128 | 148.527 | 94.48 |
| Windows | 256 | 176.744 | 120.31 |
| Windows | 512 | 194.028 | 172.65 |
| WSL Linux | 1,024 | 194.665 | 320.85 |
| WSL Linux | 1,536 | 197.019 | 474.24 |
| WSL Linux | 2,048 | 197.989 | 559.64 |

The first full WSL Linux candidate with quantum 512 reached 172.879
IDs/s (1.2915x relative to its serial baseline), narrowly missing the
1.30x acceptance requirement despite its improved short TTFT. Larger
quantums were then measured. Quantum 1,024 retained most of the explored
throughput increase with lower short latency than 1,536 or 2,048.
The full 50-burst gate was repeated at that explicit setting. Results
from the failed setting were retained, not rounded or omitted.

| Platform / quantum | IDs/s, serial → concurrent | Completed requests/s | Short p95 TTFT (ms), serial → concurrent |
|---|---:|---:|---:|
| Windows / 512 | 131.626 → 184.714 (1.403x) | 2.057 → 2.886 | 1736.190 → 210.926 |
| WSL Linux / 1,024 | 133.858 → 184.111 (1.375x) | 2.092 → 2.877 | 1700.572 → 399.858 |

Each comparison retained 200 measured successful requests, including
100 short requests, with exact text, usage, stop reason and oracle
parity. The shorter p95 fell by 87.9% and 76.5%, respectively. The
legacy server did not expose internal queue wait; the concurrent
server reported short/long median waits of 139.2/20.6 ms on Windows
and 297.5/45.2 ms on WSL Linux. The following client medians expose
the latency tradeoff rather than attributing all aggregate gain to
every request:

| Platform / request type | TTFT (ms) | Completion (ms) | First-to-last visible interval (ms) |
|---|---:|---:|---:|
| Windows short | 1474.8 → 187.3 | 1752.2 → 1220.8 | 260.4 → 1023.1 |
| Windows long | 669.9 → 821.2 | 949.3 → 1366.0 | 270.0 → 506.5 |
| WSL Linux short | 1461.4 → 344.2 | 1721.1 → 1270.1 | 261.2 → 906.6 |
| WSL Linux long | 644.8 → 825.6 | 939.8 → 1373.6 | 270.6 → 514.2 |

Long requests and the interval between visible tokens can be slower
because the scheduler yields to independent prefill and decode.
No deliberate wait is added to form a batch when only one request
is ready. Both selected configurations actually reached four active
lanes and used four-lane decode. The post-workload engine-owned peak
reported by the concurrent service was 2,269.1 MiB. Externally sampled
whole-device used VRAM rose from 2,046 to 2,432 MiB on Windows and
2,062 to 2,448 MiB on WSL Linux; median sampled GPU utilization was
99% for both serial and concurrent runs. Peak service RSS was
419.8 → 420.5 MiB and 413.2 → 415.1 MiB. These differentiate
allocator ownership from whole-device telemetry.

After the bounded ingress correction described below, both Q16
primary configurations were repeated on the final CLI build with
fresh adjacent legacy runs (candidate first, then legacy), the same
50 bursts and exact output checks. Comparing the warmer final Windows
run to the previous day's baseline gave 1.2933x, below the target.
The adjacent comparison retained the same candidate observations
and used a freshly measured identical legacy workload in that
environment; it passed without changing the configuration or
threshold. Both original and adjacent receipts are retained:

| Platform / final build | Adjacent legacy → candidate IDs/s | Short p95 TTFT (ms), legacy → candidate |
|---|---:|---:|
| Windows / 512 | 128.550 → 170.229 (1.324x) | 1769.218 → 243.724 |
| WSL Linux / 1,024 | 125.532 → 169.879 (1.353x) | 1828.407 → 448.175 |

All 200 requests per run were exact. These repeats demonstrate
the throughput and short TTFT gates on the final build despite
the different absolute laptop GPU power/clock conditions.

### F32 mixed requests

For the same four-request 3,096/82-input, 64-output fixture, the F32
pilot compared quantum 512 with 1,024. Windows measured 120.454
versus 121.162 verified IDs/s with short median TTFT 345.3 versus
672.3 ms; WSL Linux measured 118.537 versus 119.796 IDs/s with
short median TTFT 355.3 versus 683.2 ms. The smaller quantum was
selected on both platforms because it retained almost all throughput
with substantially earlier short replies. Twenty measured bursts
and three warmups per variant then gave the following results
(40 short requests; median and observed range, no p95):

| Platform / quantum 512 | IDs/s, serial → concurrent | Short median TTFT (ms) [min–max] | Short median completion (ms) |
|---|---:|---:|---:|
| Windows | 86.192 → 108.905 (1.264x) | 2438.3 [2088.1–2798.7] → 387.5 [337.6–439.8] | 2769.1 → 2125.9 |
| WSL Linux | 81.851 → 105.167 (1.285x) | 2598.5 [2221.4–2976.3] → 400.7 [345.1–462.9] | 2927.9 → 2216.5 |

All 80 requests per variant passed exact fixture/output/usage/stop
and oracle checks. Long median TTFT increased from 1,288 to 1,699
ms on Windows and 1,396 to 1,770 ms on WSL Linux; the short median
first-to-last visible interval increased from 262 to 1,675 ms and
269 to 1,758 ms. External GPU peak storage changed
2,038 → 2,386 MiB on Windows and 2,054 → 2,404 MiB on WSL Linux,
with median sampled utilization 99%. The chosen F32 service batch
limit was four, retaining strict F32 placement throughout.

The CPU mixed test used the selected compute team on each platform for
both serial and concurrent service. The actual framed long/short
inputs were 401/82 tokens with capacity 512 and eight output IDs each;
the short pair arrived 50 ms after the long pair. With four active
turns and batch size one, quantum 128 was chosen over 256 in a pilot:
it reduced short median TTFT while keeping throughput within the
same-team budget. Fifty measured bursts per configuration then gave:

| Platform / team | Verified IDs/s, serial → concurrent | Completed requests/s | Short p95 TTFT (ms), serial → concurrent |
|---|---:|---:|---:|
| Windows / 24 | 4.266 → 4.214 (0.988x) | 0.533 → 0.527 | 7545.243 → 3747.145 |
| WSL Linux / 16 | 3.841 → 3.840 (1.000x) | 0.480 → 0.480 | 8158.281 → 3689.100 |

All 200 requests in each run matched their isolated oracle and the
accompanying serial run. The 95% aggregate throughput retention and
20% short p95 reduction requirements both passed. At this prefill-heavy
shape the scheduler does not increase CPU decode parallelism across
sequences: one team serves all work. Short median completion changed
from 7,219 to 6,982 ms on Windows and 7,938 to 7,792 ms on WSL Linux;
long median completion increased from 4,748 to 7,373 ms and 4,984 to
8,295 ms. The short first-to-last visible interval increased from
209 to 4,104 ms and 234 to 4,420 ms as decode yielded between
prefill steps. Candidate short/long queue-wait medians were
2,600/343 ms and 2,710/388 ms. Peak service RSS was
1,833.8 → 1,943.4 MiB on Windows and 1,835.8 → 1,942.7 MiB on WSL
Linux, with all transient reservations released at the end.

### Two- and eight-request GPU workloads

Additional fixed bursts cover simultaneous native turns, wider
staggered transient requests and simultaneous retained/cached turns.
Each uses nine measured bursts and two warmups, with exact output
and usage parity. The P2 and P8 workloads have nine and 36 short
samples respectively; the table reports short median TTFT, not p95.

| Platform / workload | Verified IDs/s, serial → concurrent | Short median TTFT (ms) | Short median completion (ms) | Sampled peak VRAM (MiB) |
|---|---:|---:|---:|---:|
| Windows P2 native | 134.082 → 146.462 (1.092x) | 643.8 → 42.5 | 880.1 → 808.2 | 2206 → 2214 |
| WSL Linux P2 native | 131.617 → 143.447 (1.090x) | 44.8 → 45.2 | 327.0 → 838.7 | 2222 → 2230 |
| Windows P8 Responses | 132.683 → 206.916 (1.560x) | 3143.4 → 312.2 | 3410.9 → 2128.9 | 2060 → 3000 |
| WSL Linux P8 Responses | 131.462 → 209.010 (1.590x) | 3132.6 → 553.6 | 3388.3 → 2162.9 | 2076 → 3016 |
| Windows P8 cached | 79.619 → 145.435 (1.827x) | 2695.6 → 52.9 | 2957.8 → 875.6 | 2984 → 3000 |
| WSL Linux P8 cached | 80.858 → 150.077 (1.856x) | 2577.4 → 52.5 | 2861.8 → 875.4 | 3000 → 3016 |

The P2 native comparison additionally measured isolated requests on
the two servers: the largest candidate/baseline first-visible TTFT
ratio was 1.0251, the largest elapsed ratio 1.0009, and the minimum
visible-rate ratio 1.0010 across both fixed shapes and platforms.
The isolated 5% bounds passed. The simultaneous P2 result is
sensitive to which request enters the serial server first; it is
not a promise of faster completion for each possible arrival order.

The P8 cached comparison uses the **same candidate binary** in
serial mode with eight retained slots and in concurrent mode
with eight active/batched/retained slots. The old serial server
could not retain eight and is not represented as supporting it.
Each session seeds its history, then evaluates a 35-input-token
follow-up with 3,162 or 148 cached tokens and 64 output IDs.
Measured TTFT and completion refer to the follow-up request;
aggregate throughput divides verified follow-up IDs by the whole
burst lifecycle, including seed generation and session creation
and release. Both short and long native follow-up IDs matched
their independent oracles exactly.

An earlier WSL eight-session simultaneous cached run exposed an
ingress queue of four that could reject active-sized bursts before
the I/O workers obtained their sockets. The bounded ingress now
stages the active limit with a floor of four. The repeat on both
platforms used a new final release build; all eight active slots
and eight-lane decode were observed, no requests were dropped, and
all session reservations were released. The transport fix leaves
the ingress and event-drain bounds unchanged at active limits
1–4 and leaves the CPU/CUDA core binaries identical. The earlier
CPU, F32 and P2 measurements therefore describe those unchanged
configurations; the wider GPU workloads were remeasured.

For this workstation and checkpoint, four active lanes provide the
measured latency-oriented mixed configuration. Eight Q16 lanes
are a useful throughput-oriented alternative when longer
individual decode intervals are acceptable; F32 gets its best core
throughput at four. The service exposes these choices rather than
silently increasing concurrency. Retained sessions and pending
requests have independent limits and conservative admission memory
reservations; the configured slot count is not a guarantee that
each slot fits on another device.

### Instrumented phase timing

The optional numeric-only server timing mode was run separately from
the throughput gates (three measured P4 bursts, six short and six
long samples). Queue wait ends at the first compute quantum. Prefill,
decode and commit work are the sums of that request's executed
steps; batched decode work is a per-lane shared-step duration, not
additive whole-device time. TTFT and the mean interval between IDs
also include cooperative scheduling pauses.

| Platform / profile / framed input | Queue (ms) | Prefill work (ms) | Decode work (ms) | Commit work (ms) | First ID (ms) | Mean inter-ID (ms) | Total (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Windows Q16 / 82 | 132.4 | 42.0 | 432.6 | 19.6 | 174.4 | 15.65 | 1184.2 |
| Windows Q16 / 3096 | 20.9 | 315.2 | 428.7 | 29.9 | 791.0 | 7.99 | 1324.5 |
| WSL Q16 / 82 | 276.0 | 42.3 | 435.5 | 19.6 | 318.3 | 13.94 | 1216.6 |
| WSL Q16 / 3096 | 47.0 | 318.8 | 434.7 | 29.9 | 750.8 | 9.48 | 1378.5 |
| Windows CPU / 82 | 2427.5 | 465.7 | 245.6 | 44.5 | 2906.3 | 588.98 | 7067.8 |
| Windows CPU / 401 | 349.1 | 2699.6 | 243.8 | 63.1 | 6476.8 | 143.00 | 7569.6 |
| WSL CPU / 82 | 2918.4 | 567.8 | 243.3 | 62.4 | 3473.9 | 672.10 | 8251.5 |
| WSL CPU / 401 | 420.4 | 3188.5 | 267.1 | 78.2 | 7601.5 | 156.98 | 8819.5 |

Values are medians from the instrumented runs; all completed requests
passed the output oracle. First-visible server timestamps followed
first-ID timestamps by only a few microseconds for these fixtures.
The difference between work time and end-to-end elapsed time is
observable scheduling and delivery overhead, rather than additional
model computation. These small diagnostic samples are not used for
tail percentiles or production throughput claims.

### Final direct/API and correctness replay

The earlier six-shape direct versus loopback grid was rerun with the
final release binary on both platforms, retaining the original
alternating order, nine measured pairs and three CPU or eight CUDA
warmup pairs. The API/direct medians passed the 5% elapsed and
visible-rate bounds in every shape:

| Profile / mode | Windows elapsed / rate ratio | WSL Linux elapsed / rate ratio |
|---|---:|---:|
| CPU packed / Responses | 0.9998 / 1.0272 | 1.0012 / 0.9964 |
| CPU packed / cached | 1.0033 / 0.9985 | 0.9924 / 0.9973 |
| CUDA F32 / Responses | 1.0028 / 0.9977 | 0.9978 / 1.0048 |
| CUDA Q16 / Responses | 1.0054 / 0.9958 | 1.0025 / 1.0036 |
| CUDA Q16 / long Responses | 1.0030 / 0.9956 | 1.0025 / 1.0020 |
| CUDA Q16 / cached | 1.0046 / 0.9967 | 0.9937 / 1.0090 |

Maximum observed CUDA median request overhead was 0.54%.
All 184 warmup/measured row fixture and output fingerprints per
platform also matched the archived previous API grid exactly, with
unchanged model-owned CUDA peaks. These are serial direct/API
comparisons, not cross-request batch throughput. Differences in
absolute timings between measurement sessions are not used to
claim an isolated speedup.

Final workspace validation passed the locked offline build,
format/check, strict Clippy, all-target/all-feature debug and release
tests and explicit ignored CUDA tests on both Windows and native WSL
Linux: 125 ordinary plus 36 explicitly run CUDA tests, 161 each.
Real runtime/API verification also passed across CPU, F32 and Q16,
including the earlier 46 CUDA short full-logit snapshot hashes and
24 populated-4,096 checkpoint receipts per platform, native cached
replies, concurrent isolation, admission/queue/retention limits,
disconnect/blocked-reader handling, committed terminal delivery,
and explicit uncertain-state invalidation on device failure.
Repeat allocation/release checks returned to stable shared
workspace reservations and owned device allocation. The isolated
real Codex CLI 0.174.0 text/rejection replay passed on Windows;
see [Local API](API.md).

## Concurrent serving and Radix prefix caching

Measured on 2026-12-09 on Ubuntu WSL Linux (ext4 storage) with an NVIDIA
GeForce RTX 5070 Ti Laptop GPU (12 GiB VRAM, default `balanced` CUDA profile,
release build with `--features cuda`, fixed idle cooldown between repetitions,
active mid-run VRAM clock sampled per run). Every workload ran over loopback
HTTP/1.1 `POST /v1/chat/completions` with streaming SSE.

### Concurrent aggregate decode throughput (`C = 1..16`)

Uniform bursts of `C` simultaneous requests (`~50`-token prompt, `64` output
tokens) with CUDA device 0, 16 active slots and a batch ceiling of 16
(LFM3 measurements from commit `febc0da`):

| Model | Format / profile | Concurrency (`C`) | Sampling | Aggregate decode (tok/s) | TTFT p95 (ms) | ITL p95 (ms) | Observed VRAM clock (MHz) |
|---|---|---:|---|---:|---:|---:|---|
| LFM3-1.7B *(febc0da)* | Q8_0 GGUF, `balanced` | 1 | greedy | 265.1 | 19.7 | 3.70 | 14,001 |
| LFM3-1.7B *(febc0da)* | Q8_0 GGUF, `balanced` | 4 | greedy | 620.8 | 97.6 | 6.10 | 14,001 |
| LFM3-1.7B *(febc0da)* | Q8_0 GGUF, `balanced` | 8 | greedy | 937.2 | 127.0 | 8.50 | 14,001 |

### Radix prefix cache (`>5,600`-token shared system prefix)

Second-turn TTFT on a warm server reusing the shared system-prompt KV blocks
and synchronized recurrent/sliding checkpoint versus a fresh cold server
evaluating the identical second-turn prompt (`temperature = 0`, exact output
parity checked on the recorded LFM3 workload at `febc0da`).

| Model | Prompt tokens | Cached tokens | Cold TTFT (ms) | Warm TTFT (ms) | Speedup | Cold-replay parity |
|---|---:|---:|---:|---:|---:|---|
| LFM3-1.7B Q8_0 *(febc0da)* | 5,157 | 5,136 | 420.3 | 51.8 | 8.12× | Exact |

## Beyond-memory MoE execution and long-context retrieval *(historical baseline — commit `81075d4`)*

> **Historical note**: Measured on 2026-12-10 at commit `81075d4` before hybrid
> Full-GPU + Host-RAM MoE offload, maximal GPU-segment CUDA Graphs, split-K
> `Q4_0` sparse attention, and opt-in MTP defaults. Retained as a historical
> baseline only.

Measured on 2026-12-10 on Ubuntu WSL Linux (ext4 storage, 16 GiB RAM + 8 GiB
swap guest) with an NVIDIA GeForce RTX 5070 Ti Laptop GPU (12 GiB VRAM, default
`balanced` CUDA profile, release build with `--features cuda` at commit
`81075d4`). Automatic placement (`PlacementPlanner`) keeps shared weights and a
bounded per-layer LRU expert cache in VRAM (`DisjointExpertCache`) while
streaming cold experts and 11.52 GB per-layer embeddings (`LazyTensor`) from
read-only disk with 4-thread parallel `pread`, keeping host RSS under 300 MiB.

### Loopback HTTP streaming (`C = 1`, 5× steady-state runs, commit `81075d4`)

Medians and observed `[min..max]` ranges over five steady-state `>=22 s` HTTP
SSE windows (`context = 4,096`, `max_tokens = 128`, `temperature = 0`):

| Model | Artifact size | Placement / KV | Boot (s) | Prefill (tok/s) | Decode (tok/s) | ITL p95 (ms) | Peak VRAM (MiB) | Peak RSS / Swap (MiB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B UD-IQ3_XXS | 28.74 GB (2 shards) | MoE offload + lazy PLE + MTP2, `Q4_0` KV | 4.02 [3.81–5.53] | 344.6 [325.6–376.3] | 27.84 [27.22–28.91] | 84.8 [78.6–86.3] | 9,944 | 210.4 / 77.5 |

### Populated long-context needle retrieval (`Qwen4-35B-A3B UD-IQ3_XXS`, commit `81075d4`)

Single cold populated prompts with three embedded needle tokens followed by an
incremental continuation turn (`balanced` profile, `Q4_0` paged KV + sparse
indexer `top_k = 2048`):

| Configured context | Populated prompt tokens | Cold prefill (tok/s) | Cold decode (tok/s) | Needles recovered | Continuation | Peak VRAM (MiB) | Peak host HWM / Swap |
|---:|---:|---:|---:|---|---|---:|---|
| 32,768 | 31,680 | 385.4 (82.2 s) | 24.6 | 3/3 | Exact (`1,977 ms`) | 9,829 | 2.63 GiB / 0 MiB |
| 131,072 | 127,932 | 329.3 (388.5 s) | 25.1 | 3/3 | Exact (`1,225 ms`) | 10,591 | 2.63 GiB / 79 MiB |

## Hybrid GPU + Host-RAM MoE offload and wide BF16 serving *(historical — commit `8b3e073`)*

> **Historical note**: The `--host-cache-mib`, `--draft`, `--mtp-depth`, and
> `--speculation` CLI flags cited in the historical `8b3e073`–`e7e5e72` records
> below belonged to the retired pre-control-plane server CLI. On 0.1.0,
> `inference serve` reads JSONC settings only, has no speculation flag, and
> defaults Qwen4 CUDA `balanced` to target-only `off` (see [Models](MODELS.md)
> and [Control](CONTROL.md)).

Measured on 2026-12-11 on Ubuntu WSL Linux (ext4 storage, 16 GiB RAM + 8 GiB
swap guest) with an NVIDIA GeForce RTX 5070 Ti Laptop GPU (12 GiB VRAM, default
`balanced` CUDA profile, release build with `--features cuda` at commit
`8b3e073`). `plan_placement_split` fills VRAM with complete GPU-resident MoE
layers (captured in CUDA Graphs) and holds remaining MoE layers in an explicit
host-RAM budget (`--host-cache-mib`, AVX-VNNI `CpuMoePool`), eliminating MoE
disk reads during decode without swap growth. Speculative MTP (`--draft`,
`--mtp-depth`) is opt-in and disabled by default (`0`).

### Beyond-memory loopback HTTP streaming (`C = 1`, 5× steady-state runs)

Medians and observed `[min..max]` ranges over five steady-state `>=22 s` HTTP
SSE windows (`context = 4,096`, `max_tokens = 128`, `temperature = 0`):

| Model | Placement / KV | Boot (s) | Prefill (tok/s) | Decode (tok/s) | ITL p95 (ms) | Decode disk I/O (MB/tok) | Peak RSS / Swap delta (MiB) | VRAM clock (MHz) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Qwen4-35B-A3B UD-IQ3_XXS (`K=0`, default) | Hybrid GPU+RAM MoE + lazy PLE, `Q4_0` KV | 7.54 | 398.65 [390.56–412.18] | 49.39 [48.17–53.47] | 24.04 [20.64–27.66] | 0.000–0.028 | 6,828 / −0.3 | 14,001 |
| Qwen4-35B-A3B UD-IQ3_XXS (`--mtp-depth 2`, opt-in) | Hybrid GPU+RAM MoE + lazy PLE + MTP2, `Q4_0` KV | 7.79 | 380.04 [363.44–391.11] | 46.57 [36.09–53.08] | 55.16 [45.20–78.72] | 0.000–0.039 | 6,710 / 0.0 | 14,001 / 11,001 |

### Populated 130K long-context decode (`Qwen4-35B-A3B UD-IQ3_XXS`, `context = 131,072`)

Cold populated prompt (`123,931` tokens, `256` generated tokens, `temperature = 0`,
`Q4_0` paged KV + 8-split split-K sparse attention, `14,001 MHz` VRAM clock):

| Mode | Cold prefill (tok/s) | Decode (tok/s) | ITL p50 / p95 (ms) | Decode disk I/O (MB/tok) | Peak RSS / Swap delta (MiB) | Needle recovered |
|---|---:|---:|---:|---:|---:|---|
| `K=0` (default) | 311.83 (397.4 s) | 44.85 | 21.94 / 24.48 | 0.000 | 7,745 / −4 | Yes |
| `K=2` (`--mtp-depth 2`, opt-in) | 286.94 (431.9 s) | 33.57 | 0.03 / 65.58 | 0.067 | 7,933 / −1 | Yes |

### Quality and verification scope

- **Qwen4-35B-A3B UD-IQ3_XXS**: Exact `77/77` prompt tokenization (`351,274`
  tokens, up to `57,266` tokens/case) and `67/77` (`87.01%`) top-1 agreement
  (`mean KL = 0.1176`, improved from `0.1212` on `81075d4`) between `balanced`
  (`Q4_0` KV, hybrid offload, split-K sparse attention) and the `strict` F32
  reference on the sealed 77-case corpus; `24/24` tool-calling and JSON Schema
  suite pass (`100%` valid schemas); multi-turn coding agent end-to-end pass;
  `25/25` (`100%`) natural EOS stop parity; `64/64` exact greedy parity and
  lossless sampling for opt-in MTP2 plus a 40,000-draw statistical
  rejection-sampling test on that historical commit (see [Models](MODELS.md)
  for current 0.1.0 Qwen4 CUDA `balanced` target-only default and non-equivalence
  policy).

## Native full context, PCIe GPU MoE streaming, SSD prefix cache, and adaptive speculation *(commit `f94f82a`)*

Measured on 2026-12-12 on an NVIDIA GeForce RTX 5070 Ti Laptop GPU (12 GiB VRAM,
compute capability 12.0, Intel Core Ultra 9 275HX, default `balanced` CUDA
profile, release build with `--features cuda`).

### Native full-context certification and persistent SSD resume (WSL2 Linux, ext4 NVMe)

Cold prefill, multi-turn continuation, full process-restart persistent SSD
resume (with `POSIX_FADV_DONTNEED` page-cache drop so reads hit NVMe), partial
suffix invalidation, and three-needle retrieval across checkpoint-declared native
context capacities:

| Model (KV tier) | Configured / Populated | Cold prefill | Cold decode / ITL p95 | Process-restart SSD resume | Partial suffix edit hit | Needles (cold / cont / SSD) | Peak VRAM / RSS / Swap (MiB) |
|---|---:|---:|---:|---:|---:|---|---:|
| `Qwen4-35B-A3B UD-IQ3_XXS` (`Q4_0 PinnedHost` + F16 Indexer) | `1,048,576` / `125,053` | `986.7 tok/s` (`126.7 s`) | `22.01 tok/s` / `91.3 ms` | **`2.315 s`** (`125,040` cached) | — | `3/3` / `3/3` / `3/3` | `9,448` / `15,533` / `0` |
| `Qwen4-35B-A3B UD-IQ3_XXS` (`Q4_0 PinnedHost` + F16 Indexer) | `1,048,576` / `500,061` | **`998.9 tok/s`** (`500.6 s`) | `27.32 tok/s` / `89.7 ms` | **`5.268 s`** (`500,048` cached, `95×`) | — | `3/3` / `3/3` / `3/3` | `8,408` / `17,706` / `0` |
| `Qwen4-35B-A3B UD-IQ3_XXS` (`Q4_0 PinnedHost` + F16 Indexer) | `1,048,576` / **`995,037`** | **`796.7 tok/s`** (`1,249.0 s`) | `18.47–21.65 tok/s` / `149.3 ms` | **`9.705 s`** (`995,024` cached, **`129×`**) | `79.0%` (`786,432` tok) | **`3/3` / `3/3` / `3/3`** | `8,408` / `20,360` / `0` (resume) |
| `LFM3-1.7B Q8_0` (`F32`) | `262,144` / `238,875` | `1,008.1 tok/s` (`236.9 s`) | `19.19 tok/s` / `53.6 ms` | **`1.159 s`** (`238,864` cached, `204×`) | `55.3%` (`131,072` tok) | `1/3` / `0/3` / `1/3` (exact replay) | `8,486` / `177` / `0` |

### Windows Native long-context Qwen4-35B (PCIe GPU MoE streaming + F16 TC indexer)

Measured on Windows 11 native (`inference.exe serve --speculation auto --disk-cache-mib 0`,
VRAM clock `14,001 MHz`, `3/3` needles on every run):

| Populated prompt (configured ctx) | Runs | Prefill median `[min–max]` (tok/s) | Decode median `[min–max]` (tok/s) | ITL p95 median (ms) | VRAM (MiB) |
|---|---:|---:|---:|---:|---:|
| `45,406` (`131,072`) | 5 | `1,354.28 [1,311.21–1,430.51]` | `49.14 [47.06–52.70]` | `52.17` | `8,602` |
| `128,929` (`131,072`) | 3 | `1,317.52 [1,308.90–1,361.52]` | `44.42 [42.53–45.34]` | `56.40` | `8,602` |
| `514,633` (`524,288`) | 1 | `1,013.04` (`508.0 s`) | `28.66` | `95.18` | `10,842` |

## Long-context paged decode, IQ3/LRU MoE decode, and concurrent tail latency *(commit `884a18f`)*

Measured on 2026-12-12/13 on the same NVIDIA GeForce RTX 5070 Ti Laptop GPU
(12 GiB VRAM, compute capability 12.0, Intel Core Ultra 9 275HX, default
`balanced` CUDA profile, release build with `--features cuda`).

### Windows Native `Qwen4-35B` (`44K` to `1M`, `14,001 MHz`, `3/3` needles)

Shared-memory `IQ3` lookup staging, 1-spare-slot async pinned disjoint GPU LRU
swap with hit-route/DMA overlap, coalesced single-sync `TieredSparseKv` DMA, and
disjoint-host-aware `PinnedHost` KV sizing improved Windows native decode and
`1M` SSD resume across every populated depth (`--speculation auto`):

| Populated prompt (configured ctx) | Runs | Cold prefill median `[min–max]` (tok/s) | Decode median `[min–max]` (tok/s) | ITL p95 median (ms) | SSD resume (s) | VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| `45,693` (`131,072`) | 5 | `1,333.34 [1,318.40–1,420.01]` | `54.89 [53.67–58.07]` | `33.29` | — | `11,912` |
| `125,085` (`131,072`) | 5 | `1,298.56 [1,273.91–1,304.06]` | `50.81 [45.31–52.59]` | `36.90` | — | `11,912` |
| `500,221` (`524,288`) | 1 | `1,030.56` (`485.4 s`) | `33.74` | `74.67` | — | `11,778` |
| `995,613` (`1,048,576`, `PinnedHost`) | 1 cold + 3 SSD | `886.75` (`1,122.8 s`; `off`: `951.38`, `1,046.5 s`) | `21.29 [18.32–25.20]` (cold `19.94`) | `112.22` (cold `99.89`) | **`4.04 [4.01–5.19]`** (`995,600` cached) | `11,656–11,802` |


## Active 4-model matrix, looped architectures, NVFP4, and batched MTP *(historical — commit `b81c8a8`)*

Measured on 2026-12-13/14 on an NVIDIA GeForce RTX 5070 Ti Laptop GPU (12 GiB
VRAM, compute capability 12.0, Intel Core Ultra 9 275HX, default `balanced`
CUDA profile, release build with `--features cuda`).

### Loopback HTTP streaming across the 4 active models (WSL2 Linux, ext4 NVMe)

Medians and observed `[min–max]` ranges over loopback `POST /v1/chat/completions`
SSE (`temperature = 0`, `14,001 MHz` VRAM clock unless noted):

| Model | Workload / KV | Prefill median `[min–max]` (tok/s) | Decode median `[min–max]` (tok/s) | ITL p95 median (ms) | Peak VRAM (MiB) |
|---|---|---:|---:|---:|---:|
| `LFM3-1.7B Q8_0` | `C = 1`, `~2K`, `F32` (5×) | `13,441.6 [10,159.2–13,464.5]` | `274.98 [177.36–276.20]` | `3.7` | `2,210` |
| `LFM3-1.7B Q8_0` | `C = 4` / `C = 8`, `2K` (5×) | — | `628.41` / `1,095.82` agg | `6.3` / `20.0` | `2,460` |
| `Nanbeige4.3-3B Q4_K_M` | `C = 1`, `~3.5K`, `F16` (3×, `--speculation off`) | `3,649.1 [3,648.4–3,662.3]` | `82.90 [82.57–83.15]` | `12.8` | `4,764` |
| `Nanbeige4.3-3B Q4_K_M` | `C = 1`, `~30K`, `Q8_0` (`11,001 MHz`, `--speculation off`) | `1,560.1 [1,560.0–1,687.3]` (`1,725.7` @ `b81c8a8`) | `33.42 [33.35–34.39]` (`37.41` @ `b81c8a8`) | `30.8` (`27.7`) | `6,348` |
| `Nanbeige4.3-3B Q4_K_M` | `C = 4` / `C = 16`, `1K`, `F16` (`11,001 MHz`, 3×) | — | `278.16` / `583.08` agg | `15.8` / `27.3` | `6,030` |
| `Inkling-2-Mini NVFP4` | `C = 1`, `~3.6K`, `F16` (5×) | `606.5 [571.5–615.4]` | `30.12 [28.76–30.18]` | `38.8` | `10,498` |
| `Inkling-2-Mini NVFP4` | `C = 4` / `C = 16`, `2K`, `F16` (3×) | — | `55.04` / `25.22` agg | `69.2` / `3,389.5` | `10,368` / `10,620` |
| `Inkling-2-Mini NVFP4` | `C = 1`, `~28K`, `Q8_0` (1 cold + 3 cached) | `461.1` (`66.9 s`) | `28.59` | `38.4` | `10,498` |
| `Qwen4-35B-A3B UD-IQ3_XXS` | `C = 1`, `~3K`, `Q4_0` + MTP2 (5×) | `1,186.5 [1,108.1–1,292.8]` | `63.06 [60.01–67.71]` | `38.5` | `9,500` |

### Windows Native `Qwen4-35B-A3B` long-context & `1M` SSD resume (`14,001 MHz`)

Batched `K+1` `FullSparseGqa` verify, spill-free `paged_sparse_attn_q4_gqa4`,
8-warp `deltanet_decode_multi_snap`, expert-bucketed `dp4a`, and per-layer
zero-D2H `ram_mirror` upgrades (`--speculation auto`, `3/3` needles on every
run):

| Populated prompt (configured ctx) | Runs | Cold prefill median `[min–max]` (tok/s) | Decode median `[min–max]` (tok/s) | ITL p95 median (ms) | SSD resume (s) | VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| `45,492` (`131,072`) | 3 | `1,240.71 [1,219.4–1,292.7]` | `69.66 [68.91–69.76]` | `35.93` | — | `9,482` |
| `128,052` (`131,072`) | 3 | `1,185.67 [1,167.5–1,194.5]` | `72.01 [71.78–72.37]` | `37.05` | — | `9,482` |
| `514,633` (`524,288`, `a2772e8`) | 1 | `967.0` | `52.50` | `52.64` | — | `10,842` |
| `1,024,052` (`1,048,576`, `PinnedHost`) | 1 cold + 3 SSD | `812.1` (`1,261.0 s`) | `27.37 [25.93–27.47]` (cold `20.29`) | `87.37` (cold `78.08`) | `5.92 [5.82–6.10]` (`1,024,048` cached, `213×`) | `10,880–11,198` |

### Quality & Dual-OS verification (`b81c8a8`)

- **Nanbeige4.3-3B (`77` sealed cases vs full-vocabulary BF16 teacher)**:
  `0` tokenization mismatches (`86` strings / `24,791` tokens); `BF16 strict`
  `mean KL = 0.000125` (`54/54` top-1); `Q8_0` `F16`/`Q8_0` KV `0.002336` /
  `0.002971`; `Q4_K_M` `F16`/`Q8_0`/`Q4_0` KV `0.063707` / `0.068713` /
  `0.115890`; `3/3` needles at `128K`, SSD restart hit, `8/8` JSON Schema and
  `8/8` tool-calling cases passed.
- **Inkling-2-Mini NVFP4 (`77` sealed cases vs Inference `strict` F32 anchor)**:
  `0` tokenization mismatches (`84` strings / `317,800` tokens); `balanced`
  `F16` KV `mean KL = 0.062949` (`89.61%` top-1; `71` `<=16K`: `0.055680`,
  `90.14%`), `Q8_0` KV `0.057965` (`88.31%` top-1; `6/6 = 100%` on `25K–52K`
  long cases), `Q4_0` KV (with `>= Q8_0` floor on fixed window rings) `0.131335`
  (`81.82%` top-1; `71` `<=16K`: `0.119412`, `83.10%`); `3/3` needles at `32K`
  and `128K`, `11.8×` SSD restart resume (`4.91 s` vs `57.90 s`, exact greedy
  match), tool calling / JSON Schema / EOS smoke tests passed.
- **Dual-OS verification gate (`b81c8a8`)**: Locked offline `build`, `fmt`,
  `check`, dual-feature strict `clippy` (CPU-only and `--all-features -- -D
  warnings`), `224/224` non-ignored workspace tests, and `79/79` self-contained
  CUDA tests (`74` core + `5` CLI) passed on both Windows native (`303/303`)
  and Ubuntu WSL Linux, plus `7/7` real-checkpoint ext4 tests on WSL Linux
  (`310/310`). Every handwritten source file under `crates/` is at 500 lines or
  fewer (`0` violations).

## Default-mode serving, tail-latency closeout, and measured 1M capability *(historical — commit `e7e5e72`)*

Measured on 2026-12-14 on the same workstation (NVIDIA GeForce RTX 5070 Ti
Laptop GPU, 12 GiB VRAM, compute capability 12.0, Intel Core Ultra 9 275HX,
release build with `--features cuda`). All measurements below ran with that
commit's historical default serving flags (`--profile balanced`, `--speculation
auto`, and persistent SSD prefix cache enabled; retired on 0.1.0, see
[Models](MODELS.md)) over loopback `POST /v1/chat/completions` SSE
(`temperature = 0`).

Key improvements landed in this cycle:
- **Non-blocking background SSD prefix writer** (`disk_cache_bg.rs`,
  `MAX_INFLIGHT = 1`, `32 MiB` channel cap, coalesced paged-KV D2H/H2D, deferred
  post-response flush): eliminates synchronous SSD writes from cold TTFT and
  concurrent decode across all four models (`0` disk errors, exact greedy parity
  after process restart).
- **Cost-aware hysteretic `AdaptiveSpeculator`** (now in `execution/speculative/`):
  calibrates steady-state plain decode speed, gates n-gram and MTP drafts
  against realized speedup and verify cost with exponential backoff, eliminating
  default-mode latency spikes on looped dense models (`Nanbeige` `4K`/`32K`).
- **Hot PLE cache + overlapped NVMe/GPU MTP** (`arch/qwen4/`): direct-mapped
  `65,536`-slot hot PLE cache (`9.4 MiB`) + persistent 8-worker parallel NVMe
  `PleIoPool` overlapped with async `blk.40` GPU drafting.
- **Zero-spill `T8`/`T16` raw `Q4_K`/`Q5_K`/`Q6_K` small-batch MMQ & 2D `Q8_0`
  prefill** (`balanced_mmq_small{,_raw}.cuh`), **pooled shared `CudaScratch`**
  on `Inkling` (dropping `C = 16` peak device memory from `14.92 GiB` to
  `11.18 GiB`, eliminating PCIe VRAM paging), and **8-slot `LFM3` workspace
  pooling + balanced cohort dispatch** (`cohort/mod.rs`).

### Default-mode loopback HTTP serving (WSL2 Linux, ext4 NVMe, 3× medians)

| Model | Workload / KV | Prefill median `[min–max]` (tok/s) | Decode / Agg median `[min–max]` (tok/s) | ITL p95 median `[min–max]` (ms) | VRAM clock (MHz) | Peak VRAM (MiB) |
|---|---|---:|---:|---:|---:|---:|
| `LFM3-1.7B Q8_0` | `C = 1`, `~2.5K`, `F32` | `14,609.5 [6,198.0–14,708.6]` | `273.15 [271.74–273.75]` | `3.70 [3.69–3.70]` | `14,001` | `2,358` |
| `LFM3-1.7B Q8_0` | `C = 4`, `2K`, `F32` | — | `696.62 [692.00–703.47]` agg | `5.81 [5.75–5.88]` | `14,001` | `2,488` |
| `LFM3-1.7B Q8_0` | `C = 8`, `2K`, `F32` | — | `1,259.93 [1,257.85–1,259.98]` agg | `6.98 [6.86–7.62]` | `14,001` | `2,772` |
| `Nanbeige4.3-3B Q4_K_M` | `C = 1`, `~3.4K`, `F16` (`ca555b1`) | `3,699.6 [3,634.3–3,722.5]` | `82.25 [82.09–82.33]` | `12.74 [12.64–12.78]` | `14,001` | `4,764` |
| `Nanbeige4.3-3B Q4_K_M` | `C = 1`, `~28K`, `Q8_0` (cold + 3× SSD) | `1,754.1` cold (`11,001 MHz`) | `36.91 [36.90–36.95]` cached | `28.17 [28.16–28.21]` | `14,001` | `6,348` |
| `Nanbeige4.3-3B Q4_K_M` | `C = 4`, `1K`, `F16` (`dd36705`) | — | `300.22 [298.42–302.78]` agg | `13.69 [13.59–13.70]` | `11,001` | `6,024` |
| `Nanbeige4.3-3B Q4_K_M` | `C = 16`, `1K`, `F16` (`dd36705`) | — | `810.24 [800.29–820.12]` agg | `20.51 [20.26–20.55]` | `9,001` | `6,106` |
| `Inkling-2-Mini NVFP4` | `C = 1`, `~3.4K`, `F16` | `575.6 [571.0–583.4]` | `30.64 [27.82–30.76]` | `36.15 [35.38–44.30]` | `14,001` | `10,764` |
| `Inkling-2-Mini NVFP4` | `C = 4`, `2K`, `F16` (`4622a0e`) | — | `59.66 [59.57–59.68]` agg | `63.71 [62.70–64.93]` | `14,001` | `10,632` |
| `Inkling-2-Mini NVFP4` | `C = 16`, `2K`, `F16` (`4622a0e`) | — | `94.46 [94.40–95.98]` agg | `334.01 [331.84–335.99]` | `14,001` | `10,914` |
| `Qwen4-35B-A3B UD-IQ3_XXS` | `C = 1`, `~2.8K`, `Q4_0` + auto MTP | `1,374.5 [1,329.4–1,433.5]` | `65.23 [63.67–65.63]` | `29.96 [29.35–30.41]` | `14,001` | `10,982` |

### Windows Native `Qwen4-35B-A3B` long-context (`44K`, `125K`, and measured `1M` capability)

All Windows Native runs at those historical commits used their default flags
(`--profile balanced --speculation auto`, SSD prefix cache enabled, `14,001 MHz`
VRAM clock, `3/3` needles recovered on every run):

| Populated prompt (configured ctx) | Runs / Commit | Cold prefill median `[min–max]` (tok/s) | Decode median `[min–max]` (tok/s) | ITL p95 median `[min–max]` (ms) | Process-restart SSD resume (s) | Peak VRAM (MiB) |
|---|---|---:|---:|---:|---:|---:|
| `46,248` (`131,072`) | 3× (`27902cb`) | `1,452.19 [1,047.33–1,481.49]` | `74.23 [73.34–74.76]` | `28.71 [28.45–29.19]` | — | `11,280` |
| `129,678` (`131,072`) | 3× (`27902cb`) | `1,383.51 [1,346.50–1,384.56]` | `75.47 [74.89–75.82]` | `30.97 [30.95–31.69]` | — | `11,288` |
| `1,024,052` (`1,048,576`, `PinnedHost`) | 1 cold + 3 SSD (`b81c8a8`) | `812.1` (`21.0 min`) | `27.37 [25.93–27.47]` (cold `20.29`) | `87.37` (cold `78.08`) | `5.92 [5.82–6.10]` (`1,024,048` cached, `213×`) | `10,880–11,198` |

> **1M capability note**: In that historical Windows run at commit `b81c8a8`
> on this 12 GiB VRAM / 32 GiB RAM laptop workstation, `Qwen4-35B-A3B` ran
> with `1,048,576` configured native context and `1,024,052` input IDs
> actually used (`3/3` needles) at `21.0 min` cold prefill, `27.37 tok/s`
> SSD-resumed decode, and `~5.9 s` full process-restart SSD resume; these
> figures describe that historical `b81c8a8` workstation run, not the
> `e7e5e72` snapshot below or 0.1.0 release qualification.

### Historical Dual-OS verification snapshot (`e7e5e72`)

- On historical commit `e7e5e72` (not transferred to 0.1.0), locked offline
  `build`, `fmt --check`, `check --all-targets`, dual-feature strict `clippy`,
  `226/226` non-ignored workspace tests, and `79/79` self-contained CUDA tests
  passed on Windows GNU/LLVM (`305/305`) and Ubuntu WSL (`311/311` including
  6 real-checkpoint tests).
