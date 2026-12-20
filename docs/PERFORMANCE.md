# Performance

This guide explains how to measure Inference and how to read the numbers it
produces. It does not publish release benchmarks: **0.1.0 has no published
timing results.** The 0.1.0 real-checkpoint checks listed in
[Models](MODELS.md) are functional checks of correctness, caching and
concurrency, not speed qualifications.

Measurements from earlier development builds are kept in the
[performance history](PERFORMANCE-HISTORY.md). They describe specific
commits, retired profiles, hardware and clock states. Use them as evidence of
what was observed then, not as 0.1.0 results or as predictions for your
machine.

Inference makes no claim of measured superiority over other runtimes and no
promise of automatic optimal tuning. The service sizes its limits from the
memory it finds free (see [resource limits](CONTROL.md#resource-limits));
choosing a kernel, thread count, batch size or prefill quantum for a workload
is a measurement task.

## Terms

| Term | Meaning |
|---|---|
| Load | Model initialization in the process, measured separately from inference. |
| Prefill | Evaluation of the input prefix. |
| TTFT | Time to the first generated token ID. Engine benchmarks start before session setup and exclude load and tokenization; HTTP benchmarks run from request start to the first visible UTF-8 chunk. |
| Decode rate | Token IDs per second after the first ID, over the first-to-last interval. It excludes prefill. |
| Output rate including prefill | All generated IDs divided by the whole generation time. |
| Aggregate throughput | Completed output IDs of a whole burst of concurrent requests, including prefill and scheduling. It is not decode-only throughput. |
| ITL | Inter-token latency: the interval between consecutive visible tokens of one request. |
| Visible rate | `(output IDs - 1)` divided by the interval between the first and last visible text chunks, as a client sees it. |
| Model-owned CUDA peak | The engine's own device allocations. |
| Sampled GPU peak | Whole-device memory reported by the NVIDIA driver at a sampling interval. It includes other processes and is not an instantaneous allocation peak. |
| Peak RSS | Largest observed process working set, not only tensor payload. |
| Configured capacity / populated context | The context a session reserves versus the tokens actually evaluated. Only populated context says anything about long-context speed. |
| Cold / primed / restored | No prefix reuse; a prefix hit in a loaded model; a prefix restored from the SSD cache in a new process. |

## Reading a result

Before comparing two numbers, check that they agree on all of the following.

1. **Same artifact and arithmetic.** The same checkpoint (by SHA-256),
   profile (`balanced` or `strict`), CPU kernel and thread count, or CUDA
   device. Results from the retired `Q16` profile in the archive are not
   comparable with `balanced` or `strict`.
2. **Same output.** Both runs produced identical token IDs for identical
   input IDs. A speed difference between runs that generated different
   tokens is not a like-for-like comparison. `microbench` replay and
   `campaign` enforce this and fail otherwise; the other benchmarks report
   output IDs so you can check.
3. **Same populated work.** Equal input and output lengths, actually
   evaluated, and the same cache state. A restored or primed run skips most of
   the prefill a cold run performs.
4. **Same machine state.** GPU memory clock, power mode and temperature move
   results more than many code changes. In one archived campaign, the same
   laptop GPU switched between 14,301 and 11,301 MHz memory clock states,
   which corresponded to roughly 297 and 247 IDs/s at one short shape *on
   either build*. Record clocks, and pin or monitor them.
5. **Same path.** Direct engine calls, loopback HTTP and concurrent service
   bursts measure different things. HTTP adds connection setup, JSON and SSE
   framing; concurrency adds queueing and scheduling.
6. **Enough samples.** Compare medians with their observed ranges across
   repeated, interleaved runs (A, B, B, A), and keep every sample, including
   failures.

Then interpret the result in context:

- **Concurrency trades latency for throughput.** Batching more requests
  raises aggregate throughput, but an individual long request, or the gap
  between tokens of one request, can get slower because the scheduler yields
  to other prefill and decode work. Report per-request latency next to
  aggregate throughput.
- **Prefix reuse changes TTFT, not decode speed.** A hit removes prefill for
  the cached part of the prompt. It does not make each generated token
  cheaper.
- **Greedy and sampled generation differ.** Raw greedy benchmark rates are
  not sampled-stream rates: sampled output reads full logits into the host
  sampler.
- **Memory has several meanings.** Model-owned allocations, sampled
  whole-device memory and process RSS answer different questions. Say which
  one a figure is.
- **A result covers only what was run.** One model, quantization, device,
  context and workload do not characterize others. Re-measure on the target
  hardware instead of extrapolating.

## Measuring

All commands below use the pinned [LFM3-1.7B `Q8_0`](MODELS.md#lfm3-17b)
checkpoint, which is the regression baseline, and run from the repository
root. Replace the model path, add `.exe` on Windows, and use a release build
without timing features. CUDA commands need the
[CUDA prerequisites](../README.md#use-an-nvidia-gpu). The full option set of
each tool is in [Development tools](../tools/README.md).

### Single sequence, direct engine

`cpu_bench` builds deterministic inputs with exact token counts, evaluates
fresh sessions without prefix reuse and writes CSV with load, tokenization,
prefill, TTFT, decode, resident memory, input fingerprints and output IDs.

One CPU thread on logical CPU 0, packed AVX2 kernel:

```bash
cargo run --release --locked --offline -p inference-tools --bin cpu_bench -- "/path/to/LFM3-1.7B-Q8_0.gguf" --cpu 0 --context 512 --prompts 32,128 --new-tokens 8 --repeat 9 --kernel avx2-packed
```

A multicore team uses `--threads N` with a packed kernel, optionally pinned
with `--affinity` to logical CPU IDs valid for the process. Core count alone
is not a tuning policy: measure several team sizes on your processor.

CUDA, `balanced` profile, with full-shape warmups and idle intervals that
limit thermal carryover (`--workload short` uses 32 and 128 input tokens with
8 output IDs; `--workload sliding` uses 256 and 384 with 64):

```bash
cargo run --release --locked --offline -p inference-tools --bin cpu_bench --features cuda -- "/path/to/LFM3-1.7B-Q8_0.gguf" --device cuda --cuda-compute balanced --cpu all --context 512 --workload short --repeat 9 --cuda-warmups 8 --cuda-idle-ms 20000
```

Use `--cuda-compute f32` for the `strict` CUDA profile. A repeated shape may
reuse a captured CUDA graph, but never the results of input processing.

### Direct engine versus loopback HTTP

`api_bench` loads one model, alternates direct and real loopback requests,
checks that text, usage and stop state match, and times from request start to
the first visible chunk and to the final result.

```bash
cargo run --release --locked --offline -p inference-tools --bin api_bench --features cuda -- "/path/to/LFM3-1.7B-Q8_0.gguf" --profile cuda-balanced --mode responses --context 4096 --prompt-tokens 3072 --output-tokens 64 --warmups 8 --pairs 9
```

`--mode history` resends the complete conversation with each request.

### Concurrent service

`api_bench --concurrent` drives an independently started `inference` service
and checks every response against isolated execution of the same request.

```bash
cargo build --release --locked --offline -p inference-control -p inference-tools --features cuda --bin inference --bin api_bench
target/release/api_bench "/path/to/LFM3-1.7B-Q8_0.gguf" --concurrent --binary target/release/inference --profile cuda-balanced --mode responses --context 4096 --parallel 4 --bursts 50 --warmup-bursts 3 --arrival staggered --oracle once --serve-option --max-active=4 --serve-option --max-batch=4 --serve-option --max-pending=16
```

Record every argument, including arrival pattern, parallelism, burst count
and scheduling limits; they change the result as much as the code does.

### Exact replay and paired comparisons

To compare two builds rigorously, use `microbench` for hashed workloads with
full-logit replay, `campaign` for interleaved A/B runs with clock checks, and
`paired_inputs` with `paired_eval` for sealed paired evaluations. The
procedures are in [Development tools](../tools/README.md#exact-replay).

## Archive index

The [performance history](PERFORMANCE-HISTORY.md) keeps the pre-0.1.0
records verbatim, each with its commit, workload and conditions.

| Topic | Archived section |
|---|---|
| Hardware, scope and warm single-sequence results | [Historical pre-0.1.0 verification scope](PERFORMANCE-HISTORY.md#historical-pre-010-verification-scope) |
| Long restored contexts and the Qwen4 1,048,576-capacity retrieval check | [Restored context and correctness](PERFORMANCE-HISTORY.md#restored-context-and-correctness) |
| Single-thread CPU baseline | [CPU measurements](PERFORMANCE-HISTORY.md#cpu-measurements) |
| Conversation and 4,096-token context verification | [Stateful runtime verification](PERFORMANCE-HISTORY.md#stateful-runtime-verification) |
| CPU team scaling | [Multicore CPU scaling](PERFORMANCE-HISTORY.md#multicore-cpu-scaling) |
| CUDA multi-lane decode | [Independent CUDA decode cohorts](PERFORMANCE-HISTORY.md#independent-cuda-decode-cohorts-historical-q16f32--commit-deac8ff) |
| Mixed concurrent HTTP workloads | [Concurrent service workloads](PERFORMANCE-HISTORY.md#concurrent-service-workloads-historical-q16f32cpu--commit-deac8ff) |
| Batched serving and Radix prefix hits | [Concurrent serving and Radix prefix caching](PERFORMANCE-HISTORY.md#concurrent-serving-and-radix-prefix-caching) |
| Beyond-memory MoE and needle retrieval | [Beyond-memory MoE execution](PERFORMANCE-HISTORY.md#beyond-memory-moe-execution-and-long-context-retrieval-historical-baseline--commit-81075d4) |
| Full-context SSD resume | [Native full context and SSD prefix cache](PERFORMANCE-HISTORY.md#native-full-context-pcie-gpu-moe-streaming-ssd-prefix-cache-and-adaptive-speculation-commit-f94f82a) |
| Four-model serving matrix and quality checks | [Active 4-model matrix](PERFORMANCE-HISTORY.md#active-4-model-matrix-looped-architectures-nvfp4-and-batched-mtp-historical--commit-b81c8a8) |
| Default-mode serving before 0.1.0 | [Default-mode serving](PERFORMANCE-HISTORY.md#default-mode-serving-tail-latency-closeout-and-measured-1m-capability-historical--commit-e7e5e72) |
| Windows Qwen4 long context | [Windows Native Qwen4-35B-A3B long-context](PERFORMANCE-HISTORY.md#windows-native-qwen4-35b-a3b-long-context-44k-125k-and-measured-1m-capability) |
