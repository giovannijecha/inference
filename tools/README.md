# Development tools

`inference-tools` is a separate package of development binaries for raw
generation, tokenization, numerical verification and benchmarks. The service
does not need them; they are opt-in and built separately. Every tool uses the
same engine and generation path as `inference serve`, so what it measures or
verifies is the code the service runs.

The [control binary](../docs/CONTROL.md) manages the service itself. For how
to read measurements, see [Performance](../docs/PERFORMANCE.md).

## Build

Run from the repository root. Omit `--features cuda` for a CPU-only build;
with it, the build needs Clang with NVPTX and a compatible NVIDIA driver (see
the [CUDA prerequisites](../README.md#use-an-nvidia-gpu)).

```sh
cargo build --release --locked --offline -p inference-tools --bins --features cuda
cargo build --release --locked --offline -p inference-control --features cuda
```

Binaries land in `target/release/`. Add `.exe` on Windows (verified with Rust
GNU/LLVM; MSVC is unverified) and adjust the paths if Cargo uses a custom
target directory.

## Tools

| Executable | Workload |
|---|---|
| `run`, `tokenize` | Raw continuation and token IDs, without chat framing. |
| `cpu_bench`, `cpu_verify` | Native single-sequence workloads and numerical checks. |
| `runtime_verify` | Conversation, long-context and independent batch checks. |
| `api_bench`, `api_verify` | Direct versus loopback Responses, explicit history, service startup and concurrent requests. |
| `microbench` | Hashed workloads, raw timing rows, output IDs and full-vocabulary replay. |
| `campaign` | Ordered pairs of independently built `microbench` processes. |
| `paired_inputs`, `paired_eval` | Generate disjoint prompts, seal expected IDs per arm and verify five ABBA cycles. |
| `robustness` | Mixed generation, disconnects, model changes, prefix restoration and restarts against an isolated service. |

The `inference-tools` dispatcher runs the sibling binaries `campaign`,
`microbench`, `run`, `tokenize`, `cpu-bench`, `cpu-verify`, `runtime-verify`,
`api-bench` and `api-verify`, with hyphens in place of underscores, for
example `target/release/inference-tools cpu-bench ...`. Run `paired_inputs`,
`paired_eval` and `robustness` directly.

Profile names differ between tools:

| Tool | Profiles |
|---|---|
| `microbench` | `scalar`, `avx2-packed`, `avx-vnni`, `cuda-f32`, `cuda-balanced` |
| `runtime_verify` | `scalar`, `avx2-packed`, `cuda-f32`, `cuda-balanced` |
| `api_verify` | `cpu-packed`, `cuda-f32`, `cuda-balanced` |
| `api_bench` | `avx2-packed`, `cuda-f32`, `cuda-balanced` |

## Raw generation

```sh
target/release/tokenize "/path/to/model.gguf" "A short input"
target/release/run "/path/to/model.gguf" "A short input" --context 512 --max-new-tokens 8
```

`run` prints only the generated text. Without options it generates 8 tokens
in a context of 256 (or less if the model is smaller). It accepts
`--max-new-tokens`, `--context`, `--temperature`, `--top-k`, `--top-p`,
`--seed`, `--device`, `--kernel`, `--cuda-compute`, `--profile`, `--threads`,
`--affinity`, `--kv-precision`, `--vram-budget-mib`, `--host-cache-mib`,
`--disk-cache-dir`, `--disk-cache-mib`, `--speculation` and `--mtp-depth`,
each followed by a value. `run` is one of the two ways to opt into Qwen4 MTP
speculation; see [Models](../docs/MODELS.md#qwen4-35b-a3b-ud-iq3_xxs) for the
defaults and what is not guaranteed. A reproducible LFM3 check with expected
IDs is in [Models](../docs/MODELS.md#lfm3-17b).

## Workspace checks

The CPU-only checks (format, check, Clippy and tests) are listed in the
[README](../README.md#development-checks). The checks below need more.

With Clang NVPTX available (set `INFERENCE_CUDA_CLANG` if needed), CUDA
feature compilation and the non-GPU workspace tests run without opening a
physical GPU:

```sh
cargo clippy --locked --offline --workspace --all-targets --all-features -- -D warnings
cargo test --locked --offline --workspace --all-targets --all-features
```

The opt-in synthetic CUDA device suite runs serially on an NVIDIA GPU. These
commands exclude real-checkpoint and Linux ext4 file-system tests:

```sh
cargo test --release --locked --offline -p inference-engine --features cuda --lib -- --ignored --test-threads=1 --skip real_ --skip pinned_ --skip trained_ --skip packed_to_single --skip file_hash_linux_tests --skip linux_mincore --skip linux_page_cache
cargo test --release --locked --offline -p inference-engine --features cuda --test execution -- --ignored --test-threads=1
```

On Linux, the page-cache eviction tests need a disk-backed ext4 `TMPDIR`, not
`tmpfs`:

```bash
TMPDIR=/path/to/private/ext4/tmp cargo test --locked --offline -p inference-engine --lib runtime::file_hash_linux_tests -- --ignored --test-threads=1
TMPDIR=/path/to/private/ext4/tmp cargo test --release --locked --offline -p inference-engine --features cuda --lib format::gguf::cache_tests::linux_mincore -- --ignored --test-threads=1
TMPDIR=/path/to/private/ext4/tmp cargo test --release --locked --offline -p inference-engine --features cuda --lib cuda::moe::load_ram::tests::linux_page_cache -- --ignored --test-threads=1
```

## Verifiers

`runtime_verify MODEL MODE PROFILE...` exercises the library contracts on a
real checkpoint. With the pinned LFM3 checkpoint:

```sh
cargo run --release --locked --offline -p inference-tools --bin runtime_verify -- "/path/to/LFM3-1.7B-Q8_0.gguf" chat avx2-packed
cargo run --release --locked --offline -p inference-tools --bin runtime_verify --features cuda -- "/path/to/LFM3-1.7B-Q8_0.gguf" chat cuda-balanced
cargo run --release --locked --offline -p inference-tools --bin runtime_verify --features cuda -- "/path/to/LFM3-1.7B-Q8_0.gguf" long-chat cuda-balanced
cargo run --release --locked --offline -p inference-tools --bin runtime_verify --features cuda -- "/path/to/LFM3-1.7B-Q8_0.gguf" context avx2-packed cuda-f32 cuda-balanced
```

- `chat` checks exact conversation framing, newly evaluated input counts,
  cached versus fresh replay, streaming versus joined decoding, seeded
  sampling, stopping, preflight rejection, invalidation and reset.
- `long-chat` keeps a real conversation, checks that a follow-up evaluates
  only its new tokens and produces the same reply as a full replay, fills the
  context and checks rejection and reset.
- `context` evaluates 4,096 actual tokens in mixed prefill and decode and
  compares full-logit snapshots with the scalar oracle; requests beyond the
  capacity must fail. Run `context avx2-packed` without the CUDA feature for a
  CPU-only comparison. `context-fingerprints` reproduces stored receipts.
- `batch` (CUDA builds only) compares independent decode cohorts with serial
  execution.

The scalar oracle is intentionally slow. `api_verify` checks the real
service; see [Reproduce native API verification](../docs/API.md#reproduce-native-api-verification).

## Benchmarks

`cpu_bench` and `api_bench` cover single-sequence, direct-versus-HTTP and
concurrent workloads; examples are in
[Performance](../docs/PERFORMANCE.md#measuring). `cpu_bench` can optionally
run an independent local llama.cpp server with
`--reference "/path/to/llama-server"` for comparison; it is not needed for
native measurements or inference. Integration with that reference was
verified with llama.cpp b12973 (commit `59b716523`) using an offline
temporary loopback process, one compute thread, the same artifact and inputs,
F32 KV and greedy generation.

For concurrent HTTP runs, record the process arguments, including arrival
pattern, parallelism, burst count and scheduling limits. `--mode history`
resends the complete conversation with each request. The launcher maps
`--serve-option` values such as `--max-active=4` into temporary settings.

## Exact replay

Keep manifests and results outside source control, and use absolute paths.
Run `microbench hash FILE` for the release executable and each artifact, then
create a UTF-8 tab-separated manifest. Replace the example paths, hashes and
prompt IDs with verified values for the same checkpoint.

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

Repeat the `artifact` line for each shard. For a model directory, list every
file, including tokenizer and configuration files. Profiles are `scalar`,
`avx2-packed`, `avx-vnni`, `cuda-f32` and `cuda-balanced`. The output budget
must be reached by a complete greedy continuation; an early stop fails the
sample. The optional `max-batch` pins the load capacity, and timed microbench
requests use a single lane. Optional placement fields are `vram-budget-mib`,
`host-cache-mib`, `kv-precision`, `speculation` and `mtp-depth`.

| `cache` | Behavior |
|---|---|
| `cold` | Loads a fresh model per pass and disables disk reuse. File system caches may still be warm. |
| `primed` | Keeps a loaded model and requires a prefix hit after priming. |
| `restored` | Reloads the model and requires an SSD hit. Set `disk-cache-dir` to a private, dedicated directory and `disk-cache-mib` to a positive budget, supply at least 1,025 IDs, and first run `microbench prime WORK.tsv` in a separate process. |

```sh
target/release/microbench validate WORK.tsv
target/release/microbench capture WORK.tsv REFERENCE
target/release/microbench replay WORK.tsv REFERENCE REPLAY
```

Output directories must not exist yet. `RESULTS.tsv` separates load,
prefill, first ID, decode after the first ID and total generation; the
incremental validation pass runs outside the timing window. `REFERENCE.ids`
and `REFERENCE.f32le` store the generated IDs and one little-endian
full-logit row per ID, and replay compares every byte. Keep `RUN.tsv`, the
manifest and the raw rows, including failures.

## Paired runs

Prepare a separate workload file for each build; only the executable hash may
differ between otherwise identical workloads. Use one measured repetition per
process and at least two generated IDs. Pin the memory clock in MHz for CUDA,
and use a descriptive machine class for CPU.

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

Each cycle launches A, B, B, A in sequence. The first A supplies reference
data; later processes must replay it exactly and report identical placement.
CUDA campaigns use the NVIDIA driver utility `nvidia-smi` on the benchmark
host to record GPU 0 every 100 ms. At least two samples must cover generation
at the declared memory clock, with no gap over 300 ms; short or unmatched
windows fail. CPU runs need independent frequency checks on the host. The
summary compares median first-ID and decode durations with a ±3% tolerance and
includes the observed ranges. Review the raw rows, traces and exit statuses
before accepting a result.

## Paired measurements

Use `paired_eval capacity MODEL CONTEXT` to check a reservation, and generate
fixed IDs with `paired_inputs`. Capture each arm independently against a
bootstrap manifest. Seal both expected sequences, executable and artifact
hashes, settings, clock class, cache mode and input IDs before calling
`paired_eval plan MANIFEST`. Run the resulting 20 commands in order with only
one GPU owner. The reference process is external and needed only for its own
arms. For restored measurements, prime each cache and compare decode after
the first token. Keep clock traces, host receipts and raw outputs beside each
arm, and run `paired_eval verify MANIFEST RESULTS_ROOT` before interpreting
results. A change in an arm's output across repetitions invalidates that
comparison; agreement with a separate quality reference is a distinct check.

## Robustness

`robustness` runs mixed generation, client disconnects, model changes, prefix
restoration and service restarts against an isolated service. It takes the
settings file, executable, endpoint, token file, cache directory and output
directory as arguments; `--help` prints its usage. Point it at a private
settings file and cache directory, never your normal configuration.
