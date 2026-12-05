# CPU performance

Measure the actual execution workload and validate the generated result
before comparing speed. The included benchmark runs the same shared model
and generation path as the CLI.

## Reproduce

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

## Initial measurements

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
