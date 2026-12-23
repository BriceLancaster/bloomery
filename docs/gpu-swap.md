# GPU swap and Basalt passthrough

`bloomery-swap` hands the RTX 5080 from Basalt to ComfyUI, generates one or
more images, then restores Basalt. The supervisor is a separate process, so
it keeps running after Basalt stops.

Bloomery's daemon can sit in front of Basalt. Hermes then talks to
`http://127.0.0.1:8181/v1`. Chat requests for `Qwen4-35B-A3B` are forwarded
to Basalt unchanged. If a swap holds the GPU lock, those requests wait until
Basalt is back.

## Agent command

```bash
bloomery-swap --prompt "a red bicycle on a wet street"
```

Several images can share one handoff:

```bash
bloomery-swap --prompt "a red bicycle" --prompt "a blue boat"
```

Stdout is one JSON object:

```json
{"images":["/home/brice/AI/ComfyUI/output/qwen21/qwen_00001_.png"],"restored_basalt":true}
```

The same swap is available as a stdio MCP server:

```bash
bloomery-swap --mcp
```

Tool name: `generate_image`. Arguments: `prompt` (string) or `prompts`
(array of strings).

Build:

```bash
cargo build -p bloomery-swap --release
cargo build -p bloomery-daemon --release
```

A daemon built without `--features llama` can still serve the Basalt
passthrough. That is the right build for this 16 GB card: it does not load a
second model beside Basalt.

## Configuration

Defaults match Brice's Linux PC. Override them in
`~/.config/bloomery/swap.toml` or with `BLOOMERY_SWAP_*` environment
variables.

```toml
[basalt]
host = "127.0.0.1"
port = 8081
launcher = "/home/brice/run-qwen4-basalt-64k.sh"
log = "/tmp/qwen4-basalt-64k.log"

[comfy]
host = "127.0.0.1"
port = 8188
dir = "/home/brice/AI/ComfyUI"
python = "/home/brice/AI/ComfyUI/venv/bin/python"
workflow = "/home/brice/AI/ComfyUI/user/default/workflows/qwen-image-2.1-turbo.json"
output_dir = "/home/brice/AI/ComfyUI/output"
prompt_node_id = 5

[swap]
lock_path = "/tmp/bloomery-swap.lock"
idle_vram_mib = 4096
vram_wait_secs = 90
ready_wait_secs = 180
generate_wait_secs = 600
stop_wait_secs = 30
chat_wait_secs = 120
```

Environment overrides: `BLOOMERY_SWAP_CONFIG`, `BLOOMERY_SWAP_BASALT_HOST`,
`BLOOMERY_SWAP_BASALT_PORT`, `BLOOMERY_SWAP_BASALT_LAUNCHER`,
`BLOOMERY_SWAP_COMFY_PORT`, `BLOOMERY_SWAP_COMFY_DIR`,
`BLOOMERY_SWAP_WORKFLOW`, `BLOOMERY_SWAP_LOCK`.

The saved workflow is ComfyUI's UI format. The tool injects the caller
prompt into node 5 (`TextEncodeQwenImage21`) and converts the graph to the
API prompt format before `POST /prompt`.

One swap runs at a time. The lock file is the same path the daemon watches
when it holds chat requests.

Before stopping Basalt, the supervisor waits for an in-flight chat to
finish. The wait is bounded by `chat_wait_secs` (default 120) so a stuck
request cannot block the swap forever. New chats that arrive during the
swap wait until Basalt is back.

After Basalt stops, the supervisor waits until that occupant has released
the card. Leftover desktop memory under `idle_vram_mib` (default 4096) does
not block ComfyUI. If Basalt is still holding the card, ComfyUI is not
started. The limit stays configurable.

If the swap process dies after it stopped Basalt, a restore journal beside
the lock file records that Basalt must come back. A watchdog started with
the swap, the daemon, and the next `bloomery-swap` run all read that
journal and restore Basalt. If Basalt was already stopped before the swap,
the journal does not ask for a restore. The watchdog exits when that
journal is cleared, so a long-lived MCP server does not keep one idle
watchdog per swap.

Every restore path starts Basalt in its own session and leaves it running
after the process that restored it exits. Closing `bloomery-swap --mcp` or
its process tree does not stop that restored Basalt. A later swap still
finds Basalt by its listen port and can stop it.

A cancel during ComfyUI generation, including an MCP
`notifications/cancelled` for `generate_image`, interrupts the in-flight
prompt and then restores Basalt if the swap owes a restore.

`bloomery-swap` does not stop a ComfyUI process it did not start. If that
ComfyUI is still running after generation, Basalt is left stopped and the
swap reports the conflict. The generate_image result still includes the
image paths that were written. The restore journal stays in place, so
Basalt comes back after ComfyUI is closed. Starting Basalt while that
ComfyUI still holds the GPU is refused.

## Daemon passthrough

Sample daemon config for a passthrough-only boot:

```toml
port = 8181
data_dir = "/home/brice/.local/share/bloomery/data"
tier = { name = "enthusiast-16gb", emulated = false }
assay = { enabled = false, python = "python3" }

[models]

[passthrough]
enabled = true
base_url = "http://127.0.0.1:8081/v1"
model = "Qwen4-35B-A3B"
lock_path = "/tmp/bloomery-swap.lock"
hold_secs = 900
```

`GET /v1/models` and `POST /v1/chat/completions` for `Qwen4-35B-A3B` go to
Basalt. The request body and response body are not rewritten. Streaming SSE
is copied as it arrives, and the passthrough finishes the client response
when Basalt finishes the stream. After that response ends, the daemon closes
the client connection, including HTTP/1.1 keep-alive clients. Other bloomery
model names keep the existing pager path.

Basalt also answers read endpoints at the origin root. With passthrough
enabled, bloomery forwards `GET /health`, `GET /props`, `GET /slots`, and
`GET /metrics` to Basalt. Those paths are sent to Basalt's host root, not
under `/v1`. Bloomery keeps its own routes, including `GET /status`.
These read endpoints do not wait behind a held or in-flight chat. If
Basalt is down during a swap, they report that promptly.

Held chats waiting for a swap, and chats forwarded to Basalt, run off the
daemon HTTP workers. Later requests such as `GET /status` still get a
worker. Chat forwards stay serialized so Basalt still handles one chat at
a time.

Start:

```bash
bloomery-daemon --config ~/.config/bloomery/daemon.toml
```

## Hermes profile

In `/home/brice/.hermes/profiles/basalt/config.yaml`, point the profile at
bloomery and leave the rest of the model block as it is:

```yaml
model:
  default: Qwen4-35B-A3B
  provider: custom
  base_url: http://127.0.0.1:8181/v1
  api_mode: chat_completions
  context_length: 65536
```

Register the swap as a stdio MCP server in the same profile (or in the
Hermes MCP config the profile already uses):

```yaml
mcp_servers:
  bloomery_swap:
    command: /home/brice/.local/share/bloomery/bin/bloomery-swap
    args:
      - --mcp
```

If that Hermes build uses a different MCP key, keep the command and args
and put them under the key Hermes already documents. The CLI remains
available either way:

```bash
bloomery-swap --prompt "..."
```

## Hermes desktop launcher

`/home/brice/bin/hermes-with-basalt.sh` starts Basalt when 8081 is free
and starts `bloomery-daemon` when 8181 is free. On Hermes desktop exit it
stops bloomery only if that launcher started it. Basalt start and stop
behavior is unchanged.

The launcher uses the installed daemon binary and config:

```bash
BLOOMERY_BIN="/home/brice/.local/share/bloomery/bin/bloomery-daemon"
BLOOMERY_CONFIG="/home/brice/.config/bloomery/daemon.toml"
BLOOMERY_LOG="/tmp/bloomery-daemon.log"
BLOOMERY_PORT=8181
```

Wait for Basalt on 8081 before expecting Hermes chat to succeed. Bloomery
holds a chat request during a swap, then forwards it once Basalt is back.
If a swap dies after stopping Basalt, the daemon restores Basalt from the
restore journal.

## Live result on the RTX 5080 (Dec 23, 2026)

These results are recorded in
[the evidence note](superpowers/evidence/2026-12-23-gpu-swap-live.md).

`bloomery-swap` with default settings stopped Basalt, generated an image
in ComfyUI, stopped ComfyUI, and restored Basalt in 15.2 seconds.

The Hermes basalt profile points at `http://127.0.0.1:8181/v1`. Chat
through bloomery reached Basalt. Hermes called `generate_image` through
`bloomery-swap --mcp` and an image swap completed in about 27 seconds,
with Basalt restored afterward.

Streaming through the passthrough closes after `data: [DONE]`, including
plain curl over HTTP/1.1.

Installed binaries:

* `/home/brice/.local/share/bloomery/bin/bloomery-daemon`
* `/home/brice/.local/share/bloomery/bin/bloomery-swap`

Installed daemon config: `/home/brice/.config/bloomery/daemon.toml` with
`data_dir = "/home/brice/.local/share/bloomery/data"`, port 8181, and
passthrough to `http://127.0.0.1:8081/v1` for `Qwen4-35B-A3B`.

The Hermes basalt profile MCP entry:

```yaml
mcp_servers:
  bloomery_swap:
    command: /home/brice/.local/share/bloomery/bin/bloomery-swap
    args:
      - --mcp
```
