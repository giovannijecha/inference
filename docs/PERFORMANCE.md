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
including checks crossing the LFM3 sliding window. The fixed Qwen3
checkpoint was retained as a separate regression case. Native Windows and
Linux executables under WSL passed the workspace correctness checks.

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
