# Control

`inference` configures and administers the native model service. Run `inference config init` once, edit the generated JSONC file, then run `inference serve`. Windows runs the service manually. On Linux, `inference install --user` writes a systemd user unit and prints the command to enable it (0.1.0 verifies staged private binary execution on Windows GNU/LLVM and Ubuntu WSL and isolated unit-file generation on Linux; system-wide installation, bare-metal Linux, Windows MSVC, and live `systemd` activation are unverified).

## Settings

The default file is `%APPDATA%\Inference\inference.jsonc` on Windows, or `$XDG_CONFIG_HOME/inference/inference.jsonc` (falling back to `~/.config/inference/inference.jsonc`) on Linux. Use `--config FILE` before a command to select another file. A relative `--config` path resolves against the current working directory; relative paths inside the file always resolve beside the settings file. `config init` creates the settings file and two independent 32-byte random tokens with owner-only access. It refuses to overwrite an existing file. `config check` validates the file without loading a model or probing CUDA.

Settings are UTF-8 JSON with `//` line comments. Duplicate and unknown keys fail validation. Relative paths resolve beside the settings file. `model_root` is the configured storage anchor and may contain spaces or non-ASCII characters; artifact-relative paths and filenames under `model_root` must use safe ASCII path components without symbolic links, junctions, or path traversal. Manual edits apply after restart. The service writes catalog and cache limit changes atomically and preserves comments outside replaced values. The service rejects administrator changes if the settings file changed outside the service since startup.

```jsonc
{
  "version": 1,
  "listen": "127.0.0.1:8080",
  "admin_token_file": "private/admin.token",
  "inference_token_file": "private/inference.token",
  "model_root": "weights",
  "device": "cpu", // Or cuda:0
  "profile": "balanced",
  "defaults": { "context": 4096, "max_new_tokens": 256 },
  "models": []
}
```

`limits` is optional. Its fields are `host_mib`, `vram_mib`, `workspace_mib`, `disk_mib`, `max_active`, `max_pending`, and `max_batch`. Unspecified ceilings are selected from available machine capacity at startup. Explicit values bound that capacity. The model registry enforces `host_mib` and `vram_mib` across registered residents after loading using adapter-reported footprints, and plans pre-load idle LRU eviction from prior observed footprints or a VRAM-first overflow estimate (without double-charging both pools) while always clearing provable combined-cap shortages; a necessary pre-eviction can outlive a failed load, and cold split estimates do not guarantee global process memory limits or preserve every feasible cold pair. Inside the engine, hard CUDA allocator caps are armed for Nanbeige and Qwen4 after dense-weight upload, Inkling applies planner and pool bounds, and LFM3 relies on registry admission checks. `cache` is optional and accepts `path` and `limit_mib`. For CPU, `kernel` accepts `scalar`, `avx2-packed`, or `avx-vnni`; `threads` selects the bounded compute team. A packed kernel can be used with `profile: "strict"`. Each model has `id`, `path`, and optional `context` and generation overrides (`max_new_tokens`, `temperature`, `top_k`, `top_p`, `seed`). Added and pulled models also record per-file SHA-256 digests; pulls record repository and immutable commit ID.

The default listen address is IPv4 loopback. LAN listening requires a private bind address, `allow_lan: true`, and a separate `inference_token_file`. The administrator token must be distinct. All LAN requests require a credential. Administrator access stays on loopback unless `allow_remote_admin: true` is also set. **LAN HTTP carries credentials and prompts in clear text.** Use only a trusted network. Control defaults to the loopback management listener even when the inference listener uses LAN. Remote administration requires `--endpoint http://PRIVATE_IPV4:PORT --token-file FILE` and local `allow_lan: true`. The client accepts only loopback or private IPv4 addresses and does not follow redirects. Token values never appear in command arguments. LAN configuration and token enforcement are verified on loopback; physical multi-host LAN deployment is unverified in 0.1.0.

## Commands

| Command | Purpose |
| --- | --- |
| `config init` | Create settings and separate administrator and inference tokens. |
| `config check [--json]` | Validate settings. |
| `serve` | Start the configured service. |
| `models list [--json]` | List registered and resident models. |
| `models add ID PATH [--context N]` | Hash and register a local artifact; `PATH` is relative to `model_root`. |
| `models remove ID` | Unregister an idle model and preserve its files. |
| `models load ID` / `models unload ID` | Explicitly manage residency; busy unload fails. |
| `models verify ID [--json]` | Rehash every recorded file. |
| `models pull ID REPO --revision COMMIT --file NAME[=SHA256]... [--context N]` | Download selected Hugging Face files from one pinned commit, resume staging, verify every digest, and register. |
| `status [--model ID] [--json]` | Read live model, memory, queue, cache, and rate status. |
| `cache status [--model ID] [--json]` | Read cache use. |
| `cache limit MIB` | Set and persist the global cache ceiling. |
| `cache clear (--model ID \| --all) --yes` | Delete selected cache content. |
| `profile [--device cpu\|cuda:N] [--json]` | Measure local hardware bandwidth. |
| `install --user` | Write a Linux systemd user unit. |

Service commands accept `--endpoint` and `--token-file`. `--json` switches `config check` to JSON output; `profile` and HTTP-backed inspection commands (`models list`, `models verify`, `status`, `cache status`) always emit JSON and accept `--json` as a no-op. Exit status is `0` on success, `2` for CLI/schema/limit/missing-token validation (`InvalidInput`), and `1` for other errors (including I/O failures, server errors, and malformed JSONC or duplicate JSON keys in `config check`). Cache limit changes and clearing require idle affected models. The service unloads them and reopens cache writers when needed. The SSD budget is divided among model cache namespaces.

## Pulling weights

Only `models pull` uses an external program. The service invokes the system curl
directly without a shell, at `%SystemRoot%\System32\curl.exe` on Windows or
`/usr/bin/curl` on Linux. Curl handles HTTPS and accepts only HTTPS redirects.
A missing curl fails the pull with a diagnostic. Inference, local registration,
verification and all other commands work without it.

Use a public repository and a full 40-hex-digit commit ID. Repeat `--file` for
each required shard. This example uses the pinned [LFM3 artifact](MODELS.md#lfm3-17b).

```sh
inference models pull local LiquidAI/LFM3-1.7B-GGUF --revision cd0c74c575b5c416f3011b5b4c298077f26ca8c2 --file LFM3-1.7B-Q8_0.gguf=8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6
```

The service reads file sizes and any missing SHA-256 digests from the pinned
Hugging Face metadata. A supplied hash always wins. A file without an LFS
digest needs an explicit hash. The service checks its disk budget, resumes
interrupted staging on retry and computes SHA-256 itself before registration.
The response shows the verified hashes. The catalog stores them alongside
the repository and revision. Use independently obtained digests when origin
metadata alone is insufficient. Model registration, verification and pulls
are synchronous. Schedule large transfers when the service is idle. In 0.1.0,
`models pull` metadata, staging, resume, and SHA-256 verification are verified
offline with synthetic mock transports; live HTTPS pulls have not been executed.

## Running locally

Build the CLI at `target/release/inference` (add `.exe` on Windows; verified on
Windows GNU/LLVM and Ubuntu WSL). Place a supported checkpoint at `weights/model.gguf` beside the settings file after initialization. Start the server in the foreground.

```sh
inference config init
inference config check
inference serve
```

In another terminal, with the same settings, run

```sh
inference models add local model.gguf --context 4096
inference models load local
inference status --model local --json
inference models unload local
```

On Linux, after `inference install --user`, run `systemctl --user daemon-reload && systemctl --user enable --now inference.service`. To keep the user service running after logout, an administrator can enable lingering for that account with `loginctl enable-linger USER`.
