# HTTP API

`inference serve` exposes one HTTP service for every registered model. It
implements documented subsets of OpenAI Chat Completions, OpenAI Responses
and [Anthropic Messages](MESSAGES.md), plus administration routes used by the
`inference` command. Requests are stateless: a client sends the whole
conversation every time, and the service may reuse a cached prefix to avoid
recomputing it.

The examples assume the default listener `http://127.0.0.1:8080` and a model
registered as `lfm3`, as in the [quick start](../README.md#quick-start). To
change the listener, tokens or catalog, see [Control](CONTROL.md).

Examples use Bash and curl. In PowerShell, call `curl.exe` rather than the
`curl` alias and pass the body from a file with `--data-binary '@body.json'`,
or use `Invoke-RestMethod` as shown in the quick start. `Invoke-RestMethod`
waits for the full response and does not stream server-sent events.

## Routes

| Route | Result | Credential |
|---|---|---|
| `GET /health` | `{"status":"ok"}`, even with no model loaded | Inference |
| `GET /v1/models` | Catalog and load status | Inference |
| `POST /v1/chat/completions` | [Chat Completions subset](#chat-completions) | Inference |
| `POST /v1/responses` | [Stateless text Responses subset](#responses) | Inference |
| `POST /v1/messages` | [Anthropic Messages subset](MESSAGES.md), including SSE and client tools | Inference |
| `GET /health?detail=1` | Registry, resource use, scheduling, cache and generation status | Administrator |
| `GET /metrics` | Plain-text service metrics | Administrator |
| `POST /v1/models/load`, `POST /v1/models/unload` | Change residency for `{"model":"lfm3"}` | Administrator |
| `POST /admin/v1/ACTION` | [Administration](#administration) | Administrator |

Any other path returns `404` with code `route_not_found`. Methods other than
`GET`, `POST` and `DELETE` return `405`.

## Request rules

- HTTP/1.1 only. Bodies are UTF-8 JSON, at most 16 MiB; headers at most
  16 KiB.
- `POST` requires `Content-Length` and `Content-Type: application/json`
  (optionally with `charset=utf-8`). Chunked request bodies
  (`Transfer-Encoding`) are refused with `501`, and any `Content-Encoding`
  other than `identity` with `415`. `Expect: 100-continue` is supported.
- The `Host` header must be the listener's `IP:PORT`. On loopback,
  `localhost:PORT` is also accepted.
- Requests that carry an `Origin` header are refused with `403`, so web pages
  in a browser cannot call the service directly.
- Connections can be kept alive for up to 128 requests and 15 idle seconds.
  A request must arrive completely within 10 seconds.

Errors use this envelope, with `type` set to `invalid_request_error` for
statuses below 500 and `server_error` otherwise. Messages uses the
[Anthropic envelope](MESSAGES.md#errors) instead.

```json
{"error":{"message":"unknown registered model","type":"invalid_request_error","code":"model_not_found","param":null}}
```

## Authentication

Send a token as `Authorization: Bearer TOKEN`. On `POST /v1/messages` only,
`x-api-key: TOKEN` is also accepted. Send at most one credential header;
both together are rejected with `400`.

| Listener | Inference routes | Administration routes |
|---|---|---|
| Loopback (default) | No credential needed. A credential that is sent must be the inference token, otherwise `401`. | Administrator token required, otherwise `401`. |
| Private LAN address | Inference token required for model requests and `GET /health`. | `403` unless `allow_remote_admin` is enabled; then the administrator token is required. |

The two tokens are never interchangeable. Do not send the administrator token
to model routes: it does not match the inference token and is rejected.

> **Warning:** a LAN listener speaks plain HTTP. Tokens, prompts and replies
> are visible on the network. Use it only on a trusted network. See
> [LAN access](CONTROL.md#lan-access).

## Models and residency

Every generation request names a registered model ID in `model`. An unknown
ID returns `404` with code `model_not_found`. The service loads a registered
model on its first request and can evict idle models in least-recently-used
order when it needs memory for another one. Active work pins its
model, so unloading a busy model fails. `GET /v1/models` lists the catalog
and what is resident.

## Chat Completions

`POST /v1/chat/completions` accepts an ordered list of messages and returns
one assistant message.

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"lfm3","messages":[{"role":"user","content":"Name one planet."}],"max_tokens":16,"temperature":0}'
```

### Request fields

| Field | Support |
|---|---|
| `model` | Required registered ID. |
| `messages` | Required, 1 to 512 entries. Roles `system`, `developer`, `user`, `assistant` and `tool`. `content` is a string, `null`, or an array of `text` parts; any other part type is rejected. Assistant `tool_calls` and tool `tool_call_id` carry client tool history. |
| `tools` | Up to 64 `function` tools with `name`, optional `description` and `parameters` (JSON Schema). Tools run in the client. |
| `tool_choice` | `auto` (default), `none`, `required` (needs tools), or `{"type":"function","function":{"name":...}}` naming a declared tool. |
| `response_format` | `{"type":"text"}`, `{"type":"json_object"}`, or `{"type":"json_schema","json_schema":{"schema":...}}`. Schema output is constrained during generation. |
| `max_completion_tokens`, `max_tokens` | Positive output budget; the first one present wins. |
| `temperature`, `top_p`, `top_k`, `seed` | Sampling overrides, validated against the model. `temperature: 0` selects greedy decoding. |
| `stop` | A string or up to 8 strings. |
| `stream` | `true` for server-sent events. Default `false`. |
| `stream_options.include_usage` | Adds a final usage chunk when streaming. Default `true`. |
| `chat_template_kwargs.enable_thinking` | Request the chat template's thinking mode. Default `false`. |
| `n` | Only `1`. |
| `logprobs` | `true` is rejected. |

The parser reads only these fields. Other OpenAI fields are not interpreted
and have no effect, so do not rely on them.

### Response

A non-streaming reply is a `chat.completion` object with `id`, `created`,
`model`, the compute `profile`, one entry in `choices` and `usage`.
`choices[0].message.content` holds the text; it is `null` when the reply
consists only of tool calls, which appear in `message.tool_calls` with
`function.arguments` as a JSON string. A `reasoning_content` field appears
when the model emitted separable reasoning. `finish_reason` is `stop`,
`length` or `tool_calls`. `usage` reports `prompt_tokens`,
`completion_tokens`, `total_tokens` and `prompt_tokens_details.cached_tokens`.

A streaming reply sends `chat.completion.chunk` events with `delta` objects
in order, then a usage chunk with an empty `choices` array (unless
`include_usage` is `false`), then `data: [DONE]`.

```bash
curl -sS -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"lfm3","messages":[{"role":"user","content":"Name one planet."}],"max_tokens":16,"temperature":0,"stream":true}'
```

To continue a conversation, send the earlier messages, the assistant reply
and the new user message together. A prefix hit reduces the work; a miss
recomputes the history. For client tools, run the requested function and send
its result as a `tool` message with the matching `tool_call_id`.

0.1.0 live service verification covers linked single-tool round trips
(non-streaming and SSE delta reassembly on LFM3), not general multi-tool
agentic use.

## Responses

`POST /v1/responses` is a stateless, text-only subset of the Responses API.

```bash
curl -sS -N http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"lfm3","input":"Reply with a short greeting.","store":false,"stream":true,"max_output_tokens":24}'
```

### Input

`input` is a string or an array of message items. Each item has a `role` and
`content` (a string or text parts), and may carry `type: "message"`, an `id`
and a finalized `status` (`completed` or `incomplete`). Leading `system` or
`developer` items act as instructions; then come complete `user`/`assistant`
pairs, ending with a `user` message. `instructions` adds leading system text.
Leading instructions and adjacent messages with the same role are joined with
two newlines in the order supplied, and text parts are concatenated in order.
User parts must be `input_text`; assistant history accepts `output_text` or
`input_text`.

History is encoded with the model's recognized chat framing. Arbitrary
template execution, tool history and system messages in the middle of the
conversation are not accepted. Each request opens a fresh session and may
restore a matching prefix from RAM or SSD.

### Options and restrictions

- `stream` defaults to `false`. `store` may be omitted or `false`; `true` is
  rejected.
- `max_output_tokens`, `temperature` and `top_p` override the server defaults
  for the request.
- `tools` must be empty if present; `tool_choice` may be `auto` or `none`;
  `parallel_tool_calls` has no effect.
- `reasoning` must be empty or set `effort`/`summary` to `none`.
  `include: ["reasoning.encrypted_content"]` is accepted but produces no
  reasoning items.
- `text.format` may only be `{"type":"text"}`.
- `prompt_cache_key` and string-valued `client_metadata` are accepted as
  metadata. They are not storage or cache keys.
- There is no response retrieval and no `previous_response_id`.

Any other field, non-empty tool definitions, reasoning modes, annotations,
logprobs, multimodal parts and structured output formats are rejected.

### Output

A non-streaming reply is a `response` object with one assistant message
containing an `output_text` part. A streaming reply uses `text/event-stream`
with named JSON events, sequence numbers and this lifecycle:

1. `response.created`, `response.in_progress`;
2. `response.output_item.added`, `response.content_part.added`;
3. zero or more `response.output_text.delta` events, each containing
   complete UTF-8;
4. `response.output_text.done`, `response.content_part.done`,
   `response.output_item.done`;
5. exactly one successful terminal event: `response.completed` (the model
   ended its turn) or `response.incomplete` (`max_output_tokens` reached).

The terminal event carries the full response, output text and usage, and the
connection closes after it. Input usage counts the framed tokens actually
evaluated; output usage counts emitted token IDs, excluding stop and closing
frame IDs. Usage also reports cached input tokens and zero reasoning tokens.
A failure after the stream starts emits `response.failed` if the connection
is still writable, never a false completion. This is an intentionally limited
implementation of the
[Responses streaming event contract](https://developers.openai.com/api/docs/guides/streaming-responses).

## Messages

`POST /v1/messages` implements an Anthropic Messages subset with streaming
and client tools. See [Messages](MESSAGES.md).

## Administration

The `inference` command uses these routes; you rarely need to call them
directly. Append the action to `/admin/v1/` and POST a JSON object with the
administrator token. Unknown fields are rejected, and paths refer to files on
the machine that runs the service.

| Action | Body |
|---|---|
| `status`, `cache/status` | `{}` or `{"model":"lfm3"}` |
| `models/list` | `{}` |
| `models/add` | `{"model":"lfm3","path":"LFM3-1.7B-Q8_0.gguf","context":4096}` |
| `models/pull` | `{"model":"lfm3","repo":"OWNER/REPO","revision":"COMMIT","files":[{"name":"model.gguf"}]}` |
| `models/load`, `models/unload`, `models/verify`, `models/remove` | `{"model":"lfm3"}` |
| `cache/limit` | `{"limit_mib":1024}` |
| `cache/clear` | `{"model":"lfm3"}` or `{"all":true}` |

`context` is optional for add and pull. `path` is relative to `model_root`.
`COMMIT` is the full 40-character hexadecimal revision, and each file accepts
an optional `sha256`. [Download verification](CONTROL.md#pulling-weights)
completes before registration. Removing a model keeps its weights. Clearing a
cache deletes the selected SSD entries; the CLI requires `--yes` for it.
Catalog and cache-limit changes persist in the settings file.

From the repository root, using the [quick start](../README.md#quick-start)
settings, read the administrator token from its file and pass the header to
curl on standard input. For another configuration, use its `admin_token_file`.

```bash
printf 'Authorization: Bearer %s\n' "$(cat ../inference-local/private/admin.token)" |
  curl -sS http://127.0.0.1:8080/admin/v1/status \
    -H @- -H 'Content-Type: application/json' -d '{}'
```

## Concurrency and admission

All three generation routes share one scheduler, one set of memory
reservations and one pending queue. Only compatible sessions of the same
model form a decode batch, and a batch may be smaller than the active set.

The service plans `max_active`, `max_pending`, `max_batch` and
`workspace_mib` from the machine and any lower values in the settings (see
[resource limits](CONTROL.md#resource-limits)). Architectural maxima on CUDA
are 16 lanes for Nanbeige and Inkling, 8 for LFM3 and 1 for Qwen4. Actual
capacity depends on free memory, model placement and reserved context; the
concurrency verified with real checkpoints in 0.1.0 is listed per model in
[Models](MODELS.md).

| Status | Code | Meaning |
|---|---|---|
| `429` | `queue_full` | The pending queue is full. |
| `429` | `memory_limit` | The workspace reservation limit is reached. |
| `429` | `server_busy` | The socket queue is full. |
| `503` | `queue_timeout` | The request waited 120 seconds and was rejected at the next scheduler boundary. |
| `503` | `host_memory_limit`, `device_memory_limit` | Not enough host or device memory after the reserved headroom. |

Retry admission failures only after capacity is freed or existing work
finishes. Overload, budget exhaustion and pinned-model conflicts fail
explicitly; the service never silently changes placement or precision.

I/O workers and response queues are bounded. Socket ingress stages at least
four connections, or `max_active` if larger, so an active-sized burst does not
depend on immediate worker scheduling. A writer holds at most 32 queued
frames and 4 MiB of queued or in-flight payload. If generation cannot deliver
its output, the request fails instead of dropping text and reporting success.

## Prompt ordering for prefix reuse

Prefix cache keys chain cryptographic hashes over aligned 16-token blocks,
starting at token 0. Any change invalidates everything after it. To get hits
across turns and restarts:

1. **Put stable content first**: system instructions, tool schemas, rules and
   unchanging reference material, in a deterministic order.
2. **Append changing content last**: recent turns, the latest tool output and
   the current question.
3. **Keep volatility out of the prefix**: no timestamps, random request IDs or
   reordered tool definitions in the leading system prompt.

Persistent SSD storage starts at an aligned save boundary of 1,024 tokens
(`prompt.len() >= 1,025`). Automatic periodic and near-tail
(`save_boundary - 128`) SSD checkpoints are planned only from an aligned save
boundary of 4,096 tokens (`prompt.len() >= 4,097`). Below that, these
automatic checkpoints are not written, but reuse is still possible through an
already retained aligned prefix (changing only token 1,300 keeps the aligned
1,296-token prefix), RAM Radix entries, older disk prefixes and caller prefix
hints such as Chat and Messages turn boundaries. SSD writes are asynchronous
and must finish before a restart can reuse them.

## Request lifetime

A disconnect or failed generation ends that request. To retry, resend the
whole input. Reusing an HTTP connection never carries model state from one
request to the next. A clean TCP write-side shutdown from a client does not by
itself prove that its response reader has gone away.

## Verified client scope

This is a historical pre-0.1.0 record. Codex CLI 0.174.0 was exercised on
Windows with an isolated, temporary `CODEX_HOME`, a custom Responses provider,
a static text-only model catalog, no authentication, no tools and no changes
to the user's normal configuration. It sent `store:false`, `tools:[]` and
`stream:true` and supplied its previous text response in the next request.
The native server, then using the since-retired Q16 profile, produced `OK`
followed by `plum` for a two-turn codeword recall workload (300 and 626 framed
input tokens; one and three output IDs; both client exits successful). With an
intentionally smaller server capacity, the client received a context error
and exited unsuccessfully without a generated answer. The same isolated text
and context-rejection checks were replayed successfully on an earlier
pre-0.1.0 build.

The check covers only that client version and a tool-free Responses profile.
It establishes neither compatibility with other clients nor with the 0.1.0
build, and it is not a general coding-agent or full Codex provider
qualification. Use a tool-free configuration and the real context limit; do
not assume a coding agent's default prompts or tools fit or are supported.

## Reproduce native API verification

`api_verify` starts the real `inference` executable, checks replies, rejected
requests and service startup, and compares results with direct engine
execution.

```bash
cargo build --release --locked --offline -p inference-control -p inference-tools --features cuda --bin inference --bin api_verify
target/release/api_verify "/path/to/LFM3-1.7B-Q8_0.gguf" cuda-balanced target/release/inference
target/release/api_verify "/path/to/LFM3-1.7B-Q8_0.gguf" cuda-balanced target/release/inference long
target/release/api_verify "/path/to/LFM3-1.7B-Q8_0.gguf" cuda-balanced target/release/inference concurrent
```

Use `.exe` suffixes on Windows (verified with Rust GNU/LLVM; MSVC is
unverified). `--features cuda` needs the
[CUDA prerequisites](../README.md#use-an-nvidia-gpu). For CPU-only
verification, omit `--features cuda` and use the `cpu-packed` profile; use
`cuda-f32` for strict CUDA. Long mode checks the 4,096-token boundary.
Concurrent mode compares simultaneous requests with independent direct
executions.
