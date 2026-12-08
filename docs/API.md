# Local API

Inference serves the loaded model over HTTP/1.1 on `127.0.0.1` only. The
server is a client of the native generation runtime, not a second inference
implementation. It provides a bounded text-only subset of the
[OpenAI Responses API](https://developers.openai.com/api/reference/resources/responses/methods/create)
and an explicit Inference-native session interface. It is not a general
OpenAI-compatible server.

## Start the service

```sh
inference serve "/path/to/LFM3-1.7B-Q8_0.gguf" --device cpu --kernel avx2-packed --context 4096 --port 8080
```

Use a CUDA-enabled build and `--device cuda --cuda-compute q16` to select
the verified LFM3 Q16 profile. The default device is scalar CPU.
The model supplies its default HTTP identifier. LFM3 Q8_0 uses
`lfm3-1.7b-q8_0` and Mellum Thinking Q8_0 uses
`mellum2.1-12b-a2.5b-thinking-q8_0`. Use `--model-id ID` to choose an
alias for the loaded file. `--port 0`
selects an available loopback port reported at readiness. The default port
is 8080. The process loads the model once, verifies the text profile and
context, then prints the listening URL. Stop the process to unload the model.

`--context` sets the server capacity up to the loaded profile's limit.
The default is that limit. `--max-new-tokens` sets the default
request output budget (256); the sampling flags described in the README set
the default sampling policy. No request can load another file, change the
selected device, or increase the verified context.

For packed CPU placement, `--threads N` selects the compute-team size
(including the caller; default 1). Optional `--affinity CPU,...` supplies
one distinct logical CPU index per thread, caller first. See
[Performance](PERFORMANCE.md) for the measured profiles, not a universal
recommendation to use every available CPU.

| Method and path | Result |
|---|---|
| `GET /health` | Readiness, model ID, execution placement, capacity, text capability and retained session count/limit. |
| `GET /v1/models` | One loaded model in the standard model-list shape. |
| `POST /v1/responses` | Transient text generation. |
| `POST /v1/sessions` | Start a retained native conversation. |
| `GET /v1/sessions/{id}` | State and remaining context. |
| `POST /v1/sessions/{id}/turns` | Append a user turn and generate a reply. |
| `POST /v1/sessions/{id}/reset` | Clear history, keep its system message and capacity. Body: `{}`. |
| `DELETE /v1/sessions/{id}` | Release the retained conversation. |

POST requests use UTF-8 JSON with `Content-Type: application/json` and
`Content-Length`. Other content encodings, chunked requests, pipelining and
WebSockets are unsupported. Each response closes its HTTP connection; a
retained session is application state, not a TCP connection. Header and body
limits are 16 KiB and 1 MiB, respectively. Reads and each response write have
a bounded deadline. The service checks the loopback peer and Host and rejects
browser Origin requests. There is no authentication, TLS, or CORS; use it
only with trusted local native applications. It must not be exposed through
an external interface or proxy.

## Concurrent requests

Omitting the concurrency options retains the serial service and its default
two retained sessions. To opt in, for example on CUDA Q16:

```sh
inference serve "/path/to/LFM3-1.7B-Q8_0.gguf" --device cuda --cuda-compute q16 --context 4096 --port 8080 --max-active 4 --max-batch 4 --max-retained 4
```

| Option | Default | Meaning |
|---|---:|---|
| `--max-active N` | 1 | Simultaneously admitted generation turns, 1–8; use more than 1 for concurrent scheduling. |
| `--max-batch N` | 1 | Maximum ready decode lanes per evaluation, at most the active limit. LFM3 supports up to 8 on CUDA and 2 on packed CPU; target-only Mellum supports up to 2 on CUDA or packed mixed placement. Other profiles, including draft-assisted generation, require 1. |
| `--max-retained N` | 2 | Native conversations kept in memory, 1–8, independently of active turns. |
| `--max-pending N` | 16 | Concurrent pending request queue, 0–16. |
| `--workspace-mib N` | 4096 | Combined host/device engine workspace reservation limit, 1–16384 MiB, excluding loaded model weights. |
| `--prefill-quantum N` | native tile | Maximum input tokens per cooperative prefill step, 1–server capacity, only in concurrent mode. |
| `--timing true\|false` | false | Numeric phase/ID timestamps on stderr in concurrent mode; no prompt or generated-text logging. |

The scheduler advances independent conversations on the same model and
device. CUDA can group ready decode lanes; LFM3 packed CPU can group two
ready decode lanes on one compute team. Single-lane CPU profiles interleave
generation steps. Long prefill yields at the configured quantum;
work is not delayed just to accumulate a batch. This is not fused
cross-request prefill. The hardware-dependent best batch and prefill
settings are described with the measured workloads in
[Performance](PERFORMANCE.md).

Admission reserves session state and scratch and bounded shared workspaces
before allocation. It checks physical memory headroom as well as the
configured workspace reservation. A configured concurrency limit does not
guarantee that every slot fits in currently available memory. The reservation
is conservative engine accounting, not the process's resident memory or
the whole device's VRAM use.

In concurrent mode `/health` additionally reports `active_limit`,
`batch_limit`, `pending_limit`, `active`, `pending`, `peak_active`,
`decode_batch_steps`, `max_batch_used`, `workspace_reserved_bytes`, and
`workspace_limit_bytes`; CUDA also reports model-owned
`device_owned_bytes` and `device_peak_bytes`. The counts describe this
process only. Generation responses add the header
`X-Inference-Queue-Wait-Us`: elapsed time from the fully read request to
its first compute quantum, excluding upload and subsequent scheduling
pauses. The serial service does not expose this value.

At most one turn on a retained session runs at a time. A follow-up can wait
for an already completed turn's terminal delivery; concurrent operations on
different sessions are independent. A busy
session returns 409 (`session_busy`); a full pending queue or workspace
reservation returns 429 (`queue_full` or `memory_limit`), and a full
socket queue can return 429 (`server_busy`). Pending requests that have
waited 120 seconds are rejected at the next scheduler boundary with 503
(`queue_timeout`). Insufficient current
host/device memory headroom also returns 503. Retry admission failures
only after freeing capacity or waiting for existing work.

I/O workers and response queues are bounded. The socket ingress stages
at least four connections, or the configured active limit if larger,
so an active-sized simultaneous burst does not depend on immediate
worker scheduling. A writer can hold at most
32 queued frames and 4 MiB of queued or in-flight payload. If generation
cannot deliver its output, it fails rather than dropping text and reporting
success. An interrupted native turn requires reset or deletion; a successful
terminal event is sent only after the transcript has committed. A clean
TCP write-side shutdown from a client is not, by itself, proof that its
response reader has disconnected.

## Standard text Responses subset

```sh
curl -N http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"lfm3-1.7b-q8_0","input":"Reply with a short greeting.","store":false,"stream":true,"max_output_tokens":24}'
```

The `model` must match the loaded ID. `input` can be a string or an array of
plain-text message items. `stream` defaults to false; `store` defaults to
false in this local subset, and true is rejected. `max_output_tokens`,
`temperature` and `top_p` override the server defaults for this request.

Messages have a `role` and `content` (string or text parts), optionally type
`message`, an item ID, and finalized status. Supported roles are leading
`system` or `developer` instructions, then user/assistant turns ending in a
user message. `instructions` supplies additional leading system text.
Leading instructions and adjacent same-role messages are joined with two
newlines in supplied order; text parts are concatenated in order. Assistant
history accepts plain `output_text` or `input_text`. Historical text is
encoded using the recognized chat framing; no arbitrary template execution,
tool history or mid-conversation system messages are accepted. Each request
evaluates its supplied history from a fresh session. `prompt_cache_key` and
string-valued `client_metadata` are accepted as metadata, not storage or
reuse keys. There is no Responses object retrieval or `previous_response_id`.

`tools` must be empty if supplied; `tool_choice` may be `auto` or `none`.
`parallel_tool_calls` has no effect without tools. `reasoning` must be empty
or explicitly disabled; requesting `include:["reasoning.encrypted_content"]`
does not produce reasoning items. Plain output format is the only supported
format. Nonempty tool definitions, reasoning modes, annotations, logprobs,
multimodal parts, structured outputs and unknown fields are rejected.

Non-streaming replies contain a `response` object with one assistant message
and an `output_text` part. Streaming replies use `text/event-stream` with
named JSON events, sequence numbers and this lifecycle:

- `response.created`, `response.in_progress`;
- `response.output_item.added`, `response.content_part.added`;
- zero or more `response.output_text.delta` events containing complete UTF-8;
- `response.output_text.done`, `response.content_part.done`,
  `response.output_item.done`;
- exactly one successful terminal event: `response.completed` (model end
  token) or `response.incomplete` (`max_output_tokens`).

The connection closes after the terminal event. The latter contains the
full response, output text and usage. Input usage counts framed tokens
actually evaluated; output usage counts emitted IDs, excluding stop and
closing-frame IDs. The transient path reports zero cached/reasoning tokens.
Failures after the stream starts emit `response.failed` if the connection
is writable, never a false completion. This is an intentionally limited
implementation of the [Responses streaming event contract](https://developers.openai.com/api/docs/guides/streaming-responses).

## Explicit native sessions

Create a retained session:

```json
{"model":"lfm3-1.7b-q8_0","context":4096,"system":"Answer briefly."}
```

Send it to `POST /v1/sessions`. The response includes `id`, `model`,
`context`, `position`, `remaining` and `valid`. `context` defaults to the
server capacity. For each `POST /v1/sessions/{id}/turns`, send:

```json
{"user":"Remember the codeword plum. Reply only OK.","stream":true,"max_output_tokens":24,"temperature":0}
```

The native turn also accepts `top_k` and `seed`, using the same sampler as
the CLI. The response reports `session_id`, `text`, `token_ids`, newly
evaluated `input_tokens`, `output_tokens`, reused prefix `cached_tokens`, committed
`position`, `remaining`, and `stop_reason` (`end_of_sequence` or
`token_limit`). For streaming, the events are `session.started`,
`text.delta` and `session.completed` (with the full result). A failed turn
emits `session.failed`. LFM3 retains the exact generated IDs and closing
frame. Mellum's chat template strips the prior assistant's reasoning when a
new user message arrives. The server reuses the common token prefix while
its keys are available and evaluates the rest of the canonical conversation.
Reset clears the conversation. Deletion releases the session. Retained state is
in-memory only and ends with the process. The default and opt-in concurrent
limits are described above.

The full framed input, requested output budget and closing frame must fit
before generation begins. Invalid input, unsupported fields and context
rejections produce non-2xx JSON `error` objects and preserve valid retained
history. Unknown models, routes or sessions return 404; session-limit and
invalidated-session conflicts return 409. Device and transport failures are
explicit. A retained session with a failed generation or uncertain response
delivery requires reset or deletion before another turn. There is no silent
history truncation, device fallback, or on-disk prompt logging.

## Verified client scope

Codex CLI 0.174.0 was exercised on Windows with an isolated, temporary
`CODEX_HOME`, custom Responses provider, static text-only model catalog, no
authentication, no tools, and no changes to the user's normal configuration.
It sent `store:false`, `tools:[]`, `stream:true`, and supplied its previous
text response in a subsequent request. The actual native Q16 server produced
`OK` followed by `plum` for a two-turn codeword recall workload (300 and 626
framed input tokens; one and three output IDs; both client exits successful).
With an intentionally smaller server capacity, the client received a context
error and exited unsuccessfully without a generated answer. Use a tool-free configuration and
the actual context limit; do not assume the default coding-agent prompts or
tools fit or are supported. The tested profile is a text client, not a
general coding agent or a full Codex provider.

The same isolated real-client text and context-rejection checks were
replayed successfully on the scalability milestone's final build.
The ordinary Codex configuration was not used or changed.

No compatibility is claimed for other versions, Jecode, Claude Code, Chat
Completions or Anthropic Messages. The API contract above is independent of
any particular client and does not require Codex to be installed.

## Reproduce native API verification

```sh
cargo build --release --locked --offline -p inference-cli --features cuda --bin inference --example api_verify
target/release/examples/api_verify "/path/to/LFM3-1.7B-Q8_0.gguf" cuda-q16 target/release/inference
target/release/examples/api_verify "/path/to/LFM3-1.7B-Q8_0.gguf" cuda-q16 target/release/inference long
target/release/examples/api_verify "/path/to/LFM3-1.7B-Q8_0.gguf" cuda-q16 target/release/inference concurrent
```

Use `.exe` suffixes on Windows. Select `cpu-packed` or `cuda-f32` for the
corresponding profile. The verifier compares real HTTP replies with direct
conversations and the CLI, checks error and session behavior, and the long
mode checks the populated 4,096-token session boundary. The concurrent mode
starts a real bounded service and compares independent outputs and retained
state with isolated direct conversations. No external inference runtime is
used.
