# Anthropic Messages

`POST /v1/messages` accepts the Anthropic Messages request shape for local
text generation and client tool use. The `model` value must be a model
registered with Inference. Requests are stateless: send the earlier turns
again to continue a conversation. Inference does not contact Anthropic.

This page covers what is specific to Messages. Listener, transport and
admission rules shared by all routes are in [HTTP API](API.md).

## Headers

| Header | Rule |
|---|---|
| `anthropic-version` | Optional. If present, it must be `2023-06-01`; any other value returns `400`. |
| `x-api-key` or `Authorization: Bearer ...` | The inference token. Optional on loopback; required on a LAN listener. Send only one of the two. See [authentication](API.md#authentication). |
| `Content-Type` | `application/json`. |

## Request

| Field | Support |
|---|---|
| `model`, `max_tokens`, `messages` | Required. `max_tokens` is a positive integer. 1 to 512 messages. |
| `system` | A string or an array of text blocks. |
| `messages[].role` | `user` or `assistant`. The last message must be from `user`; assistant prefill is rejected. |
| `messages[].content` | A string, or an array of `text` blocks, assistant `tool_use` blocks and user `tool_result` blocks. |
| `tools` | Up to 64 named client tools, each with an object `input_schema`. Tools run in the client. |
| `tool_choice` | `auto`, `none`, `any`, or a named `tool`. |
| `stream` | Boolean. When `true`, the reply uses Anthropic named SSE events. |
| `temperature`, `top_p`, `top_k` | Validated against the loaded model's sampling limits. |

Every other top-level field, message field and content block type returns
`400`. That includes images, documents, thinking, citations, server tools,
`disable_parallel_tool_use` and `tool_result` blocks with `is_error: true`.

`stop_sequences` is also rejected. The engine can stop at custom strings but
does not yet report which one matched, so Messages refuses the field rather
than return an incorrect `stop_reason` or `stop_sequence`.

The text of a `tool_result` block reaches the model as a tool message in the
shared chat prompt. The server never runs a tool.

## Response

The JSON reply has `id` (`msg_...`), `type: "message"`, `role: "assistant"`,
`content`, `model`, `stop_reason`, `stop_sequence` and `usage`.

- `content` holds `text` blocks and client `tool_use` blocks with an object
  `input`.
- `stop_reason` is `end_turn`, `max_tokens` or `tool_use`. `stop_sequence` is
  always `null`.
- `usage.input_tokens` counts the complete prompt, including tokens served
  from the prefix cache. `usage.output_tokens` counts generated token IDs.
  Both counts use the local model's tokenizer.

## Streaming

A streaming reply sends named events in this order: `message_start`, zero or
more groups of `content_block_start`, `content_block_delta` and
`content_block_stop`, then `message_delta` and `message_stop`. There is no
`[DONE]` sentinel.

- Text arrives as `text_delta` events while generation runs, as long as the
  request has no tools.
- When tools are present, the server buffers the model output until it can
  parse tool calls, then emits valid content blocks. Tool input arrives as
  `input_json_delta` events whose `partial_json` pieces form one JSON object.
- A generation failure after the stream starts emits an `error` event and
  closes the stream.

## Errors

Errors on this route use the Anthropic envelope:

```json
{"type":"error","error":{"type":"invalid_request_error","message":"..."}}
```

The `type` follows the HTTP status: `authentication_error` (401),
`permission_error` (403), `not_found_error` (404), `request_too_large` (413),
`rate_limit_error` (429), `overloaded_error` (529), `api_error` (other 5xx)
and `invalid_request_error` otherwise.

## Tool use example

Ask a question and declare a client tool:

```json
{
  "model": "lfm3",
  "max_tokens": 128,
  "messages": [{"role": "user", "content": "What is the weather in Rome?"}],
  "tools": [{
    "name": "weather",
    "description": "Look up weather",
    "input_schema": {
      "type": "object",
      "properties": {"city": {"type": "string"}},
      "required": ["city"]
    }
  }]
}
```

If the reply contains a `tool_use` block, run the tool in the client. Then
send a new request that repeats the history, adds the assistant's
`tool_use` turn and returns the result in a user `tool_result` block with the
same ID. The ID below is illustrative; use the one from the reply.

```json
{
  "model": "lfm3",
  "max_tokens": 128,
  "messages": [
    {"role": "user", "content": "What is the weather in Rome?"},
    {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1_1", "name": "weather", "input": {"city": "Rome"}}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1_1", "content": "Sunny"}]}
  ]
}
```

Send either body with the same request shape as other routes:

```bash
curl -sS http://127.0.0.1:8080/v1/messages \
  -H 'Content-Type: application/json' \
  -H 'anthropic-version: 2023-06-01' \
  --data-binary @request.json
```

## Compatibility scope

The wire shapes and event order were checked against Anthropic's
[Create a Message](https://platform.claude.com/docs/en/api/messages/create),
[Streaming messages](https://platform.claude.com/docs/en/build-with-claude/streaming)
and [client tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview)
documentation on 2026-12-15. Inference implements the subset above, not the
complete Claude API.

0.1.0 live service verification covers text generation and linked
single-tool `tool_use` / `tool_result` round trips (non-streaming and SSE
`input_json_delta` reassembly on LFM3). It is not a general multi-tool
agentic certification.
