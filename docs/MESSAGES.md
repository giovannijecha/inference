# Anthropic Messages compatibility

`POST /v1/messages` accepts the Anthropic Messages request shape for local text
generation and client tool use. The `model` value must match a registered local
model. Requests are stateless: send prior turns again for a continuation.

The supported version is `anthropic-version: 2023-06-01`. The header may be
omitted by direct local clients. On a LAN listener, send the configured
inference credential as `x-api-key` or `Authorization: Bearer ...`; see
[API.md](API.md) for access rules. Inference does not contact Anthropic.

## Request coverage

| Field | Support |
|---|---|
| `model`, `max_tokens`, `messages` | Required. `max_tokens` is a positive integer. Up to 512 messages. |
| `system` | String or array of text blocks. |
| `messages[].content` | String or array of text, assistant `tool_use`, and user `tool_result` blocks. |
| `tools` | Up to 64 named client tools, each with an object `input_schema`. Tools execute in the client. |
| `tool_choice` | `auto`, `none`, `any`, or a named `tool`. |
| `stream` | Boolean. Uses Anthropic named SSE events when true. |
| `temperature`, `top_p`, `top_k` | Validated against the loaded model's sampling limits. |

Other request fields and content block types return a 400 error. This includes
images, documents, thinking, citations, server tools, tool-result error flags,
`disable_parallel_tool_use`, `stop_sequences`, and assistant prefill. The
engine can stop at custom strings but does not yet expose which sequence
matched, so Messages rejects `stop_sequences` rather than reporting an
incorrect `stop_reason` or `stop_sequence`. Text in a user tool-result block
is passed to the shared model prompt as a tool message; no tool is run by the
server.

## Response coverage

The JSON response has `id` (`msg_...`), `type: "message"`, `role: "assistant"`,
`content`, `model`, `stop_reason`, `stop_sequence`, and `usage`.
`content` contains text and client `tool_use` blocks with object `input`.
`stop_reason` is `end_turn`, `max_tokens`, or `tool_use`; `stop_sequence` is
always `null`. `usage.input_tokens` counts the complete prompt, including
tokens satisfied by the internal prefix cache, and `usage.output_tokens`
counts generated IDs. These counts describe the local model tokenizer.

Streaming uses named events in this order: `message_start`, zero or more
`content_block_start` / `content_block_delta` / `content_block_stop` groups,
`message_delta`, and `message_stop`. Text deltas use `text_delta`; tool input
uses `input_json_delta` whose `partial_json` forms an object. The stream has
no `[DONE]` sentinel. Text-only responses emit text deltas while generation
runs. When tools are enabled, the server buffers the model output until it
can parse the tool calls, then emits valid content blocks. A generation failure
after stream start emits an `error` event and closes the stream.

Errors use the Anthropic envelope:

```json
{"type":"error","error":{"type":"invalid_request_error","message":"..."}}
```

## Example

```json
{
  "model": "local",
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

If the response contains a `tool_use` block, run the tool in the client and
send its result in a new request with the assistant response in the history:

```json
{
  "model": "local",
  "max_tokens": 128,
  "messages": [
    {"role": "user", "content": "What is the weather in Rome?"},
    {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1_1", "name": "weather", "input": {"city": "Rome"}}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1_1", "content": "Sunny"}]}
  ]
}
```

The wire shapes and event order were checked against Anthropic's official
[Create a Message](https://platform.claude.com/docs/en/api/messages/create),
[Streaming messages](https://platform.claude.com/docs/en/build-with-claude/streaming),
and [client tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview)
documentation on 2026-12-15. Inference implements the subset above, not the
complete Claude service API. 0.1.0 live service verification covers text
generation and linked single-tool `tool_use` / `tool_result` round trips
(non-streaming and SSE `input_json_delta` reassembly on LFM3), not general
multi-tool agentic certification.
