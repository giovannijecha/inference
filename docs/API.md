# HTTP API

Use `inference config init` and `inference serve`. The service starts with an
empty catalog on `127.0.0.1:8080`. In another terminal, register a checkpoint
with `inference models add local model.gguf`. See [Control](CONTROL.md)
for paths, hardware profiles, optional limits and remote administration.
Request bodies are UTF-8 JSON. Streaming replies use server-sent events.

## Routes and credentials

| Route | Result | Credential |
| --- | --- | --- |
| `GET /health` | `{"status":"ok"}` even with no loaded models | Inference |
| `GET /v1/models` | Catalog and load status | Inference |
| `POST /v1/chat/completions` | Chat Completions subset | Inference |
| `POST /v1/responses` | Stateless text Responses subset | Inference |
| `POST /v1/messages` | [Anthropic Messages subset](MESSAGES.md), including SSE and client tools | Inference |
| `GET /health?detail=1` | Registry, resource use, scheduling, cache and generation status | Admin |
| `GET /metrics` | Plain-text service metrics | Admin |
| `POST /v1/models/load`, `POST /v1/models/unload` | Residency change for `{"model":"local"}` | Admin |
| `POST /admin/v1/…` | Management operations below | Admin |

Send `Authorization: Bearer TOKEN`. Messages clients can also use `x-api-key`.
Use one credential header per request. On loopback, inference requests may
omit the token. A supplied credential must match. Administration always
requires the distinct administrator token. Do not send it to model routes.

An explicit private IPv4 listener requires `allow_lan` and authentication on
every route, including readiness. Remote administration is disabled unless
`allow_remote_admin` is also enabled. The service keeps a loopback listener
for local administration. **HTTP exposes tokens, prompts and replies in clear
text. Use a trusted network only.**

## Administration

Append the action to `/admin/v1/` and POST a JSON object. The paths in
requests refer to files on the service machine. Unknown fields are rejected.

| Action | Body |
| --- | --- |
| `status`, `cache/status` | `{}` or `{"model":"local"}` |
| `models/list` | `{}` |
| `models/add` | `{"model":"local","path":"model.gguf","context":4096}` |
| `models/pull` | `{"model":"local","repo":"OWNER/REPO","revision":"COMMIT","files":[{"name":"model.gguf"}]}` |
| `models/load`, `models/unload`, `models/verify`, `models/remove` | `{"model":"local"}` |
| `cache/limit` | `{"limit_mib":1024}` |
| `cache/clear` | `{"model":"local"}` or `{"all":true}` |

For add and pull, `context` is optional. Replace `COMMIT` with the full
40-digit hex revision. Each file accepts an optional `sha256` string.
[Download verification](CONTROL.md#pulling-weights) runs before registration.
Removing a model preserves its weights. Cache clearing deletes selected SSD
entries. The CLI requires `--yes` for this operation. Catalog changes and
cache limit changes persist in the settings file.

## Concurrent requests

Supply a registered `model` ID with every generation request. The service
loads models on demand and can evict idle models in least-recently-used order.
Active work pins its model. A busy unload fails. All three generation routes
share admission, memory reservations and the pending queue. Only compatible
sessions of one model can form a decode batch.

The planner bounds `max_active`, `max_pending`, `max_batch` and
`workspace_mib` using the machine profile and any lower settings. A batch
may be smaller than the active set. Engine architectural maxima on CUDA are
16 lanes for Nanbeige and Inkling, eight for LFM3 and one for Qwen4; actual
capacity depends on available memory, model placement and reserved context,
and 0.1.0 verified real-checkpoint concurrency limits are documented per model
in [Models](MODELS.md).

### Client prompt-ordering guidance for persistent prefix caching

Prefix cache keys chain cryptographic hashes over aligned 16-token blocks from
token 0 forward. To maximize hit rate across turns and server restarts:

1. Place **stable content first**: system instructions, tool schemas, coding
   rules, and unchanging repository context belong at the beginning of the
   prompt in a deterministic order.
2. Append **changing content last**: keep recent conversation turns, latest tool
   outputs, and the active user query at the end. Persistent SSD storage begins
   at aligned `save_boundary >= 1,024` tokens (`prompt.len() >= 1,025`), while
   automatic periodic and near-tail (`save_boundary - 128`) SSD checkpoint
   planning is enabled only for aligned `save_boundary >= 4,096` tokens
   (`prompt.len() >= 4,097`). Below `4,096`, automatic periodic/near-tail
   checkpoints are not generated, though an edit after an already-retained
   aligned prefix (for example, changing only token `1,300` preserves the
   aligned `1,296`-token prefix), available RAM Radix entries, older disk
   prefixes, or caller-supplied prefix hints (such as Chat/Messages turn
   boundaries) can still be reused; SSD writes are asynchronous and must drain
   before expecting disk reuse.
3. Avoid **prefix-busting volatility**: do not inject current timestamps, random
   request IDs, or reordered tool definitions into the leading system prompt.

A full pending queue or workspace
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
success. A clean
TCP write-side shutdown from a client is not, by itself, proof that its
response reader has disconnected.

## Standard text Responses subset

```sh
curl -N http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","input":"Reply with a short greeting.","store":false,"stream":true,"max_output_tokens":24}'
```

The `model` must match a registered model ID (loaded on demand). `input` can be a string or an array of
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
uses a fresh session and may restore a matching prefix from RAM or SSD.
`prompt_cache_key` and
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
closing-frame IDs. The terminal usage object reports cached input tokens and
zero reasoning tokens.
Failures after the stream starts emit `response.failed` if the connection
is writable, never a false completion. This is an intentionally limited
implementation of the [Responses streaming event contract](https://developers.openai.com/api/docs/guides/streaming-responses).

## Chat Completions

Clients send a model ID, an ordered message list and optional generation
limits. For a model registered as `local`, a streaming request to
`POST /v1/chat/completions` can use this body.

```json
{
  "model": "local",
  "messages": [{"role": "user", "content": "Name one planet."}],
  "temperature": 0,
  "max_tokens": 16,
  "stream": true,
  "stream_options": {"include_usage": true}
}
```

Read the SSE deltas in order until `[DONE]`. To continue, send the original
messages, the assistant response and the new user message together.
A prefix hit can reduce the work required for this request. A miss
recomputes the supplied history.

Supported Chat Completions subset: roles `system`, `developer`, `user`,
`assistant`, and `tool` (up to 512 messages, text content parts only); up to 64
`function` client tools executed by the client with `tool_choice` (`auto`,
`none`, `required`, or named function); `response_format` (`text`,
`json_object`, or `json_schema`); `max_completion_tokens` / `max_tokens`,
`temperature`, `top_p`, `top_k`, `seed`, up to 8 `stop` strings, `stream`,
`stream_options.include_usage`, and `chat_template_kwargs.enable_thinking`.
Only `n = 1` is accepted; `logprobs: true`, multimodal parts, and unknown
fields are rejected. 0.1.0 live service verification covers linked single-tool
round trips (non-streaming and SSE delta reassembly on LFM3), not general
multi-tool agentic certification.

## Request lifetime

A disconnect or failed generation ends that request. To retry, resend the
input and history. Reusing an HTTP connection does not transfer model state
between requests. A missing route returns HTTP 404.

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
replayed successfully on an earlier pre-0.1.0 build.
The ordinary Codex configuration was not used or changed.

This historical client check covers only that version and Responses profile.
It does not establish compatibility with other clients or the current build.

## Reproduce native API verification

```sh
cargo build --release --locked --offline -p inference-control -p inference-tools --features cuda --bin inference --bin api_verify
target/release/api_verify "/path/to/LFM3-1.7B-Q8_0.gguf" cuda-balanced target/release/inference
target/release/api_verify "/path/to/LFM3-1.7B-Q8_0.gguf" cuda-balanced target/release/inference long
target/release/api_verify "/path/to/LFM3-1.7B-Q8_0.gguf" cuda-balanced target/release/inference concurrent
```

Use `.exe` suffixes on Windows (verified on Rust GNU/LLVM; MSVC is unverified).
`--features cuda` requires the CUDA build prerequisites in [README](../README.md);
omit `--features cuda` and select `cpu-packed` for CPU-only verification, or
`cuda-f32` for strict CUDA. The verifier checks replies, rejected requests and
service startup. Long mode checks the 4,096-token boundary. Concurrent mode
compares simultaneous requests with independent direct executions.
