# Control

`inference` is the command-line program that configures, starts and
administers the local model service. This guide is the reference for its
settings file, credentials, paths and commands. For a first run, follow the
[quick start](../README.md#quick-start); for client requests, see the
[HTTP API](API.md).

## How the pieces fit

1. `inference config init` creates a settings file and two tokens.
2. `inference serve` reads the settings and runs the service in the
   foreground until it is stopped.
3. While the service runs, the other commands (`models`, `status`, `cache`)
   send authenticated administration requests to it over HTTP. They do not
   edit files themselves: the service validates each change, applies it and
   writes the settings file.

`config check`, `profile` and `install --user` work without a running
service.

## Settings file

### Location

| Platform | Default path |
|---|---|
| Windows | `%APPDATA%\Inference\inference.jsonc` |
| Linux | `$XDG_CONFIG_HOME/inference/inference.jsonc`, or `~/.config/inference/inference.jsonc` when `XDG_CONFIG_HOME` is unset |

Put `--config FILE` before the command to use another file, for example
`inference --config ./local/inference.jsonc serve`. Every command that should
act on that service needs the same `--config`.

### Path resolution

Where a relative path starts depends on where you enter it.

| Path | Resolved against |
|---|---|
| `--config FILE` | The current working directory, once, when the command starts. A symbolic link at the final component is not followed. |
| Paths inside the settings file (`admin_token_file`, `inference_token_file`, `model_root`, `cache.path`, `models[].path`) | The directory that contains the settings file. Absolute paths are used as written. |
| `PATH` in `models add ID PATH` and file names in `models pull` | `model_root`. |

`model_root` may contain spaces and non-ASCII characters, and it must exist
before `models add`. Paths below it must be relative and consist of safe
ASCII components: letters, digits, `.`, `_` and `-`, no `.` or `..`
components, no trailing dot, no Windows device names such as `CON` or `NUL`,
and no symbolic links or junctions. Every catalog entry must resolve inside
`model_root`. Paths in administration requests always refer to files on the
machine that runs the service.

### `config init`

`config init` writes this file, creates `private/admin.token` and
`private/inference.token` beside it, and creates missing directories. Each
token is an independent 32-byte random secret written as 64 hexadecimal
characters with owner-only access (mode `0600` in a `0700` directory on
Linux, a private ACL on Windows). The two tokens are always different.
`config init` refuses to overwrite an existing settings file.

```jsonc
{
  "version": 1,
  "listen": "127.0.0.1:8080",
  "admin_token_file": "private/admin.token",
  "inference_token_file": "private/inference.token",
  "model_root": "weights",
  "device": "cpu",
  "profile": "balanced",
  "models": []
}
```

`config init` does not create `model_root`. Create the `weights` directory
beside the settings file before adding a local model; `models pull` creates
it when needed.

### Format and editing rules

Settings are UTF-8 JSON with `//` line comments, at most 1 MiB. Unknown keys,
duplicate keys and out-of-range values fail validation. `config check`
validates the file without loading a model or probing CUDA.

Edits you make by hand take effect when the service restarts. The service
writes catalog and cache-limit changes atomically and preserves comments
outside the values it replaces. If the file changed on disk after the service
started, the service refuses further administration changes until it is
restarted; this prevents it from overwriting your edits.

### Reference

| Key | Default | Meaning |
|---|---|---|
| `version` | required | Must be `1`. |
| `listen` | `"127.0.0.1:8080"` | IPv4 address and port. Anything other than loopback requires `allow_lan`. |
| `allow_lan` | `false` | Allow a private IPv4 listener. Requires `inference_token_file`. See [LAN access](#lan-access). |
| `allow_remote_admin` | `false` | Allow administration over a LAN listener. Requires `allow_lan`. |
| `admin_token_file` | `"private/admin.token"` | Administrator token. |
| `inference_token_file` | none | Inference token. Generated settings set it to `"private/inference.token"`. Must be a different file from the administrator token. |
| `model_root` | `"weights"` | Directory that holds model artifacts. |
| `device` | `"cpu"` | `"cpu"` or `"cuda:N"`. CUDA requires a CUDA build. |
| `profile` | `"balanced"` | `"balanced"` or `"strict"`. On CUDA, `strict` selects F32 compute. See [numerical policy](ARCHITECTURE.md#numerical-policy). |
| `kernel` | see below | CPU only: `"scalar"`, `"avx2-packed"` or `"avx-vnni"`. |
| `threads` | one | CPU only, `1` to `256`. More than one thread requires `avx2-packed` or `avx-vnni`. |
| `limits` | planned | Optional resource ceilings, below. |
| `cache` | planned | Optional `path` (default `data/prefix` beside the settings file) and `limit_mib` for the SSD prefix cache. |
| `defaults` | engine defaults | Optional `context`, `max_new_tokens` (default 256), `temperature`, `top_k`, `top_p` and `seed` applied to every model. |
| `models` | `[]` | The catalog, up to 256 entries, normally written by `models add` and `models pull`. |

When `kernel` is omitted on CPU, `strict` uses `scalar`, and `balanced` uses
`avx-vnni` if the processor supports it and `scalar` otherwise. A packed
kernel can be combined with `strict`.

Each `models` entry has `id`, `path` and optional `context`,
`max_new_tokens`, `temperature`, `top_k`, `top_p` and `seed`. IDs are 1 to 128
characters from letters, digits, `.`, `_` and `-`, and must be unique. Added
and pulled models also record `files` with per-file SHA-256 digests; pulled
models record `repo` and the immutable commit in `revision`. A model without
`context` uses `defaults.context`, or the checkpoint's full native context if
that is unset.

### Resource limits

At startup the service measures free host memory, free VRAM on the selected
device and free disk space beside the settings file, then plans its limits.
Values in `limits` can only lower the planned ceilings.

| Field | Range | Planned value when omitted |
|---|---|---|
| `host_mib` | 1 or more | Available host memory minus 5% of total (at least 512 MiB). |
| `vram_mib` | 1 or more | Free VRAM minus 1,024 MiB. |
| `disk_mib` | 1 or more | Free disk minus 5% (at least 1,024 MiB). Also caps pulls. |
| `max_active` | 1 to 16 | One per 2,048 MiB of VRAM (GPU) or host memory (CPU), between 1 and 16. |
| `max_pending` | 0 to 64 | Four times `max_active`, at most 64. |
| `max_batch` | 1 to 16, not above `max_active` | `max_active` on GPU; at most 2 on CPU. |
| `workspace_mib` | 1 to 16,384 | Three quarters of the device or host capacity. |

The default SSD cache limit is a quarter of the disk budget, at most 51,200
MiB. Startup fails if no host memory, or no VRAM on a CUDA device, remains
after the reserved headroom.

The registry enforces `host_mib` and `vram_mib` across resident models using
the footprints adapters report after loading. Before a load it plans idle
least-recently-used eviction from earlier observed footprints, or from a
VRAM-first overflow estimate that does not charge both pools twice, and it
always clears shortages it can prove against the combined caps. A necessary
eviction can outlive a failed load, and cold split estimates do not guarantee
global process memory limits or preserve every feasible pair of models.
Inside the engine, hard CUDA allocator caps are armed for Nanbeige and Qwen4
after the dense weights are uploaded, Inkling applies its planner and pool
bounds, and LFM3 relies on the registry admission checks.

## Credentials and access

| Token | Default file | Used for |
|---|---|---|
| Administrator | `private/admin.token` | Every `/admin/v1/` action, `/health?detail=1`, `/metrics`, `/v1/models/load` and `/v1/models/unload`. The `inference` service commands use it by default. |
| Inference | `private/inference.token` | Model routes. Optional on loopback. Required for inference routes on a LAN listener. |

Token files must be regular files containing exactly 64 hexadecimal
characters (a trailing newline is allowed). On Linux they must be owned by the
current user with no group or other permissions. Token values are never
accepted as command arguments: pass a different file with `--token-file FILE`.
The full request rules are in [HTTP API](API.md#authentication).

## LAN access

LAN access is off by default. To enable it:

1. Set `listen` to a private IPv4 address of this machine and a port, such as
   `"192.168.1.20:8080"`. Wildcard and public addresses are refused.
2. Set `"allow_lan": true` and keep an `inference_token_file` that differs
   from the administrator token.
3. Restart the service.

> **Warning:** LAN traffic is plain HTTP. Tokens, prompts and replies cross
> the network unencrypted. Use LAN access only on a network you trust.

On a LAN listener, model requests and `GET /health` need the inference
token. Administration requires the separate administrator token and explicit
permission for remote administration. The `Host` header must name the
listener's IP address and port.

The service binds one listener only. After `listen` moves to a LAN address,
nothing listens on loopback, so the `inference` service commands, which
default to `http://127.0.0.1:PORT`, cannot reach it. Administration over a
LAN listener requires `"allow_remote_admin": true` on the service and, for
the CLI, `--endpoint http://PRIVATE_IPV4:PORT` plus `"allow_lan": true` in the
settings file the CLI reads. Without `allow_remote_admin`, LAN administration
requests receive `403`. The CLI connects only to loopback or private IPv4
endpoints over `http://`, never follows redirects and sends the token only in
the `Authorization` header.

LAN configuration and token enforcement were verified on loopback in 0.1.0.
Physical multi-host LAN deployment is unverified.

## Commands

```text
inference [--config FILE] COMMAND
inference --help | --version
```

| Command | Purpose |
|---|---|
| `config init` | Create settings and separate administrator and inference tokens. |
| `config check [--json]` | Validate settings. With `--json`, print `{"valid":true}`. |
| `serve` | Start the configured service in the foreground. |
| `models list [--json]` | List registered and resident models. |
| `models add ID PATH [--context N]` | Hash a local artifact under `model_root` and register it. |
| `models remove ID` | Unregister an idle model. Its files are kept. |
| `models load ID` / `models unload ID` | Change residency explicitly. Unloading a busy model fails. |
| `models verify ID [--json]` | Rehash every recorded file and compare digests. |
| `models pull ID REPO --revision COMMIT --file NAME[=SHA256]... [--context N]` | Download selected Hugging Face files from one pinned commit, verify them and register. |
| `status [--model ID] [--json]` | Read live model, memory, queue, cache and rate status. |
| `cache status [--model ID] [--json]` | Read cache use. |
| `cache limit MIB` | Set and persist the global SSD cache limit. |
| `cache clear (--model ID \| --all) --yes` | Delete selected SSD cache content. |
| `profile [--device cpu\|cuda:N] [--json]` | Measure local hardware bandwidth. |
| `install --user` | Write a Linux systemd user unit. |

Service commands (`models`, `status`, `cache`) accept `--endpoint
http://HOST:PORT` and `--token-file FILE`. The default endpoint is
`http://127.0.0.1:` followed by the port in `listen`, and the default token is
`admin_token_file`. Service commands print the JSON returned by the service;
`profile` prints its own JSON result. For `models list`, `models verify`,
`status`, `cache status` and `profile`, `--json` is accepted and changes
nothing.

The CLI waits up to 600 seconds for `models pull`, 300 seconds for
`models add`, `models verify` and `models load`, and 30 seconds for other
service commands. Registration, verification and pulls run synchronously in
the service, so schedule large ones while it is idle.

Exit status is `0` on success and `2` for invalid command-line usage and
settings or limit validation errors. Other failures exit with `1`, including
I/O errors, token file problems, HTTP errors returned by the service,
malformed JSONC and duplicate JSON keys in `config check`.

## Registering models

`models add ID PATH` accepts three kinds of `PATH`, always relative to
`model_root`:

- **A single file**, such as `LFM3-1.7B-Q8_0.gguf`.
- **The first shard of a split GGUF**, named `NAME-00001-of-0000N.gguf`. Keep
  all shards in the same directory; every shard is hashed and recorded.
  Selecting any other shard fails.
- **A directory**, such as a Safetensors checkpoint with its tokenizer and
  configuration files. Every file is hashed, up to 512 files and 16 levels
  deep. Links and special files are refused.

The response lists the recorded path and the SHA-256 of each file. The
catalog stores these digests separately from execution settings;
`models verify ID` rehashes the whole recorded file set. Registering a model
does not load it: the first generation request or `models load` does.

A model's context is a capacity ceiling. Actual occupancy, concurrency and
KV placement depend on free memory at run time. See [Models](MODELS.md) for
supported checkpoints.

## Pulling weights

`models pull` is the only command that uses an external program. The
service runs the operating system's curl directly, without a shell:
`%SystemRoot%\System32\curl.exe` on Windows and `/usr/bin/curl` on Linux. Curl
is limited to HTTPS, including redirects (at most five). If curl is missing,
the pull fails with a diagnostic; every other feature works without it.

Use a public repository, a full 40-character commit ID and one `--file` for
each required file or shard. This example pulls the pinned
[LFM3 artifact](MODELS.md#lfm3-17b):

```sh
inference models pull lfm3 LiquidAI/LFM3-1.7B-GGUF --revision cd0c74c575b5c416f3011b5b4c298077f26ca8c2 --file LFM3-1.7B-Q8_0.gguf=8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6
```

The service:

1. Reads the file list, sizes and LFS SHA-256 digests for the pinned commit
   from Hugging Face metadata, and checks that the metadata names that exact
   commit. A digest you supply always wins; a file without an LFS digest
   needs one.
2. Checks the total size against the disk budget (`limits.disk_mib`) and the
   remaining free space.
3. Downloads into `model_root/.inference-staging/OWNER/REPO/COMMIT/`. An
   interrupted download keeps its partial file and resumes on retry.
4. Computes the SHA-256 of every file itself, then moves the verified set to
   `model_root/OWNER/REPO/COMMIT/` and registers it with the repository,
   commit and digests.

Origin metadata is only as trustworthy as the origin. When that matters,
supply independently obtained digests with `--file NAME=SHA256`.

In 0.1.0, metadata handling, staging, resume and SHA-256 verification were
verified offline with synthetic transports. Live HTTPS pulls have not been
run.

## Prefix cache management

Each model gets its own namespace under the cache path (default `data/prefix`
beside the settings file), and the SSD budget is divided among those
namespaces. `cache limit MIB` must not exceed the disk budget and persists to
the settings file. Changing the limit or clearing a cache requires the
affected models to be idle; the service unloads them and reopens cache
writers when needed. `cache clear` deletes cached prefixes only, never model
files, and the CLI requires `--yes`.

## Running the service

### Windows

Run `inference.exe serve` in a terminal and keep it open. `install --user` is
not available on Windows.

### Linux user service

`inference install --user` writes `inference.service` to
`$XDG_CONFIG_HOME/systemd/user/` (or `~/.config/systemd/user/`). The unit runs
the current executable as `"<executable>" --config "<settings file>" serve`,
restarts it on failure and is not enabled automatically. Enable it with:

```bash
systemctl --user daemon-reload && systemctl --user enable --now inference.service
```

To keep the user service running after logout, an administrator can enable
lingering for that account with `loginctl enable-linger USER`.

0.1.0 verified staged private executables on Windows GNU/LLVM and Ubuntu WSL
and unit-file generation on Linux. System-wide installation, bare-metal
Linux, Windows MSVC and live `systemd` activation are unverified.
