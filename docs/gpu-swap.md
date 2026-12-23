# GPU swap and Basalt passthrough

`bloomery-swap` hands the RTX 5080 from Basalt to ComfyUI, generates one or
more images, then restores Basalt. The supervisor is a separate process, so
it keeps running after Basalt stops.

Bloomery's daemon can sit in front of Basalt. Hermes then talks to
`http://127.0.0.1:8181/v1`. Chat requests for `Qwen4-35B-A3B` are forwarded
to Basalt unchanged. If a swap has Basalt stopped, those requests wait until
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

After Basalt stops, the supervisor waits until that occupant has released
the card. Leftover desktop memory under `idle_vram_mib` (default 4096) does
not block ComfyUI. If Basalt is still holding the card, ComfyUI is not
started. The limit stays configurable.

## Daemon passthrough

Sample daemon config for a passthrough-only boot:

```toml
port = 8181
data_dir = "/home/brice/.local/share/bloomery"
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
    command: /home/brice/bloomery/target/release/bloomery-swap
    args: ["--mcp"]
```

If that Hermes build uses a different MCP key, keep the command and args
and put them under the key Hermes already documents. The CLI remains
available either way:

```bash
bloomery-swap --prompt "..."
```

## Hermes desktop launcher

`/home/brice/bin/hermes-with-basalt.sh` currently starts Basalt when 8081 is
free. After this change it should also start bloomery when 8181 is free,
and stop bloomery on exit only if that launcher started it. Do not stop
Basalt independently of the existing session logic.

Suggested additions, using the same "start only if the port is free"
rule:

```bash
BLOOMERY_BIN="/home/brice/bloomery/target/release/bloomery-daemon"
BLOOMERY_CONFIG="/home/brice/.config/bloomery/daemon.toml"
BLOOMERY_LOG="/tmp/bloomery-daemon.log"
BLOOMERY_PORT=8181

bloomery_port_open() {
  timeout 2 bash -c "exec 3<>/dev/tcp/127.0.0.1/$BLOOMERY_PORT" 2>/dev/null
}

# after Basalt is started or confirmed already running:
if ! bloomery_port_open && [ -x "$BLOOMERY_BIN" ]; then
  "$BLOOMERY_BIN" --config "$BLOOMERY_CONFIG" >>"$BLOOMERY_LOG" 2>&1 &
  BLOOMERY_PID=$!
fi

# in cleanup, after Hermes has exited:
if [ -n "$BLOOMERY_PID" ]; then
  kill -TERM "$BLOOMERY_PID" 2>/dev/null
fi
```

Wait for Basalt on 8081 before expecting Hermes chat to succeed. Bloomery
holds a chat request during a swap, then forwards it once Basalt is back.
