# Development tools

Build the tools separately from the service. Omit `--features cuda` for
a CPU-only build; `--features cuda` requires Clang 22 NVPTX and a compatible
NVIDIA driver (see [README](../README.md)). Use `.exe` on Windows (verified
with Rust GNU/LLVM; MSVC is unverified) and adjust paths if Cargo has
a custom target directory.

```sh
cargo build --release --locked --offline -p inference-tools --bins --features cuda
cargo build --release --locked --offline -p inference-control --features cuda
target/release/tokenize "/path/to/model.gguf" "A short input"
target/release/run "/path/to/model.gguf" "A short input" --context 512 --max-new-tokens 8
```

The `inference-tools` dispatcher runs sibling binaries (`campaign`, `microbench`,
`run`, `tokenize`, `cpu-bench`, `cpu-verify`, `runtime-verify`, `api-bench`,
`api-verify`) using hyphens in place of underscores. Invoke `paired_inputs`,
`paired_eval`, and `robustness` directly as standalone binaries. The
[control binary](../docs/CONTROL.md) manages the service separately.

| Executable | Workload |
|---|---|
| `run`, `tokenize` | Raw continuation and token IDs, without chat framing |
| `cpu_bench`, `cpu_verify` | Native single-sequence workloads and numerical checks |
| `runtime_verify` | Conversation, long-context and independent batch checks |
| `api_bench`, `api_verify` | Direct vs loopback Responses, explicit history, service startup and concurrent requests |
| `microbench` | Hashed workload, raw timing rows, output IDs and full-vocabulary replay |
| `campaign` | Ordered pairs of independently built microbench processes |
| `paired_inputs`, `paired_eval` | Generate disjoint prompts, seal expected IDs per arm and verify five ABBA cycles |
| `robustness` | Exercise mixed generation, disconnects, model changes, prefix restoration and restarts in an isolated service |

See [service verification](../docs/API.md#reproduce-native-api-verification)
and [measurements](../docs/PERFORMANCE.md) for executable examples. Profile
names are tool-specific: `microbench` accepts `scalar`, `avx2-packed`,
`avx-vnni`, `cuda-f32`, and `cuda-balanced`; `runtime_verify` accepts `scalar`,
`avx2-packed`, `cuda-f32`, and `cuda-balanced`; `api_verify` accepts
`cpu-packed`, `cuda-f32`, and `cuda-balanced`; `api_bench` accepts
`avx2-packed`, `cuda-f32`, and `cuda-balanced`.
For concurrent HTTP runs record the process arguments, including arrival
pattern, parallelism, burst count and scheduling limits. `--mode history`
resends the complete conversation with each request. The benchmark launcher
maps `--serve-option` values such as `--max-active=4` into temporary settings.

## Paired measurements

Use `paired_eval capacity MODEL CONTEXT` to check a reservation. Generate
fixed IDs with `paired_inputs`. Capture each arm independently against a
bootstrap manifest. Seal both expected sequences, executable and artifact
hashes, settings, clock class, cache mode and input IDs before calling
`paired_eval plan MANIFEST`. Run the resulting 20 commands in order with
only one GPU owner. The reference process is external and required only
for its own arms. For restored measurements prime each cache and compare
decode after the first token. Retain clock traces, host receipts and raw
outputs beside each arm. Run `paired_eval verify MANIFEST RESULTS_ROOT`
before interpreting results. A change in an arm's output across repetitions
invalidates that comparison. Agreement with a separate quality reference
is a distinct check.

## Exact replay

Keep manifests and results outside source control. Use absolute paths.
Run `microbench hash FILE` for the release executable and each artifact.
Create a UTF-8 tab-separated manifest. Replace the example paths, hashes
and prompt IDs with verified values for the same checkpoint.

```text
inference-micro-v1
model	/path/to/model.gguf
artifact	/path/to/model.gguf	<lowercase-sha256>
executable-sha256	<lowercase-sha256>
profile	cuda-balanced
clock-class	14001
context	4608
prompt-ids	65 66 67 68
output-tokens	65
warmups	1
repetitions	1
cache	cold
seed	0
```

Repeat the `artifact` line for each shard. For a model directory list every
file, including tokenizer and config files. Profiles are `scalar`,
`avx2-packed`, `avx-vnni`, `cuda-f32` and `cuda-balanced`. The output budget
requires a complete greedy continuation. Early stops fail the sample.
The optional `max-batch` pins the load capacity. Timed microbench requests
use a single lane. Optional placement fields are `vram-budget-mib`,
`host-cache-mib`, `kv-precision`, `speculation` and `mtp-depth`.

- `cold` loads a fresh model per pass and disables disk reuse. File system
  caches may be warm.
- `primed` keeps a loaded model and requires a prefix hit after priming.
- `restored` reloads the model and requires an SSD hit. Set
  `disk-cache-dir` to a private, dedicated directory and `disk-cache-mib`
  to a positive budget. Supply at least 1,025 IDs. First run
  `microbench prime WORK.tsv` in a separate process.

```sh
target/release/microbench validate WORK.tsv
target/release/microbench capture WORK.tsv REFERENCE
target/release/microbench replay WORK.tsv REFERENCE REPLAY
```

Output directories must be new. `RESULTS.tsv` distinguishes load,
prefill, first ID, decode after the first ID and total generation.
The incremental validation pass runs outside the timing window.
`REFERENCE.ids` and `REFERENCE.f32le` store the generated IDs and one
little-endian full logit row per ID. Replay compares every byte.
Keep `RUN.tsv`, the manifest and raw rows, including failures.

## Paired runs

Prepare a separate workload file for each build. Only the executable
hash may change between otherwise identical workloads. Use one measured
repetition per process and at least two generated IDs. Pin the memory clock
in MHz for CUDA. Use a descriptive machine class for CPU.

```text
inference-campaign-v1
arm-a	/absolute/path/a/microbench	/absolute/path/a/WORK.tsv	<sha256-a>
arm-b	/absolute/path/b/microbench	/absolute/path/b/WORK.tsv	<sha256-b>
cycles	5
```

```sh
target/release/campaign plan PAIR.tsv
target/release/campaign dry-run PAIR.tsv PLAN
target/release/campaign run PAIR.tsv RESULTS
```

Each cycle launches A, B, B, A sequentially. The first A supplies reference
data. Subsequent processes must replay it exactly and report identical
placement. CUDA campaigns use the NVIDIA driver utility `nvidia-smi`
on the benchmark host to record GPU 0 every 100 ms. At least two samples
must cover generation at the declared memory clock, with no gap over
300 ms. Short or unmatched windows fail. CPU runs require independent
frequency checks on the host. A summary compares median first-ID and
decode durations with a ±3% tolerance and includes the observed ranges.
Review the raw rows, traces and exit statuses before accepting a result.
