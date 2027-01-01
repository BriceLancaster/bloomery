# GPU swap and inference passthrough

`bloomery-swap` hands the GPU from the local inference engine to ComfyUI,
generates images or a video, then restores that engine. The default engine
is Basalt. The same tool can target llama.cpp or Ollama. The supervisor is a
separate process, so it keeps running after Basalt or llama.cpp stops, and
after Ollama unloads its model.

Bloomery's daemon can sit in front of the chosen engine. Hermes then talks to
`http://127.0.0.1:8181/v1`. Chat requests for the configured model are
forwarded to that engine unchanged (with `chats_only`, a chat without tools
also gets thinking turned off). If a swap holds the GPU lock, those
requests wait until the engine is back.

Agents that need to pick up this tool can follow the
[GPU swap skill](../skills/gpu-swap/SKILL.md).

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

`restored_basalt` means the configured engine, whichever it is. The object also
holds `restored_slots` and `slot_note`
([llama.cpp](#select-llamacpp-or-ollama)), and `saved_agents` and `agent_note`
([agents](#keep-agents-across-a-swap)). The examples here leave them out.

The same swap is available as a stdio MCP server:

```bash
bloomery-swap --mcp
```

Tool name: `generate_image`. Arguments: `prompt` (string) or `prompts`
(array of strings). `generate_video` appears beside it when videos are set up.

Videos go the same way once a workflow is set up: see [Videos](#videos).

Build:

```bash
cargo build -p bloomery-swap --release
cargo build -p bloomery-daemon --release
```

A daemon built without `--features llama` can still serve the Basalt
passthrough. That is the right build for this 16 GB card: it does not load a
second model beside Basalt.

## Videos

`--video` runs another workflow in the same swap. The video starts from the
prompt alone or from a picture, or it goes on from a finished video:

```bash
bloomery-swap --video --prompt "a red fox trots through fresh snow"
bloomery-swap --video --prompt "it looks up at the camera" --image ~/fox.png
bloomery-swap --video --prompt "it runs off into the trees" --extend ~/fox.mp4
```

```json
{"videos":["/home/brice/AI/ComfyUI/output/video/ltx-2.5-text_00001_.mp4"],"restored_basalt":true}
```

Set up one or more workflows in `swap.toml`. Without them there is no video tool,
and pictures work the same either way.

```toml
[video]
# generate_wait_secs = 600               # default: the same as for a picture
# comfy_args = ["--reserve-vram", "1"]   # for the ComfyUI that a video starts

[video.text]
workflow = "/home/brice/.local/share/bloomery/workflows/ltx-2.5-text.json"
prompt_node_id = 5

[video.picture]
workflow = "/home/brice/.local/share/bloomery/workflows/ltx-2.5-picture.json"
prompt_node_id = 5
image_node_id = 6

[video.extend]
workflow = "/home/brice/.local/share/bloomery/workflows/ltx-2.5-extend.json"
prompt_node_id = 5
video_node_id = 6

[video.extend.sound]          # makes the new part as loud as the old one
frames_node_id = 64
old_node_id = 72
new_node_id = 73
volume_node_id = 68
```

The files are in `crates/bloomery-swap/workflows`:

| file | makes | needs |
|---|---|---|
| `ltx-2.5-text.json` | about 5 s at 1280x704, 24 fps, with sound | LTX-2.5 distilled |
| `ltx-2.5-picture.json` | the same from a picture, in the picture's shape | LTX-2.5 distilled |
| `ltx-2.5-extend.json` | a longer copy of an MP4: 5 s more, with sound | LTX-2.5 distilled |
| `wan-2.1-1.3b-text.json` | 5 s at 832x480, 16 fps, no sound; the small model, for tests | Wan 2.1 1.3B |

They use only nodes that come with ComfyUI (0.50.0). LTX-2.5 has a licence of its
own (<https://huggingface.co/Lightricks/LTX-2.5>). It has to be accepted before the
download, and it asks you to say that a video was made by a model.

Any other workflow works too. Save it in ComfyUI with **Export (API)**, because the
swap can't read the subgraphs in a normal save. `prompt_node_id` is the node with
the prompt, in its `text` or `prompt` input. `image_node_id` is the `LoadImage`
node, and `video_node_id` the `LoadVideo` node. The video may be saved by ComfyUI's SaveVideo or by VideoHelperSuite.

To load a GGUF model, change node 1 of a workflow. This needs the ComfyUI-GGUF
nodes:

```json
"1": { "class_type": "UnetLoaderGGUF", "inputs": { "unet_name": "<file>.gguf" } }
```

### Make a video longer

`--extend` (in MCP: `extend`) takes the full path of an MP4 and makes a new file: the
whole old video, then about 5 seconds more. The old file stays as it is. Give it the
new file to go on again, as often as you like. Each round takes about as long as the
one before, because the model gets only the end of the video.

In the prompt, say what happens and what is heard next, not what is already there.

The model gets the last 49 frames (2 s) and their sound, and both are held fixed while
it makes what follows. So motion, voices and background sound go on, where the last
frame alone would lose them. Lightricks' own pipeline makes long videos the same way,
with 25 frames. What left the picture more than 2 s ago is forgotten, and may look
different when it comes back.

ComfyUI joins the two parts. The pictures of a video from these workflows are copied,
not encoded again. For that the new part needs exactly the old frame rate, and a joined
file reads as 24.0008, so node 57 rounds it. A video from elsewhere is encoded again to
match, and its new part is made at about 1280x704 and scaled to its size. The model
gives its pictures back a little paler; nodes 75 and 76 undo that by the last old frame.

The sound is encoded again as a whole each time. Three things shape it:

* In the first pass it follows the prompt more closely (`audio_cfg` in node 62; 1 turns
  that off), and the second pass keeps it.
* The model may make the new part much louder or quieter than the old one. With the
  `[video.extend.sound]` table the swap first runs the workflow only up to the sound and
  measures two previews. Then it lets it finish with the volume that makes the new part
  as loud as the last 4 s of the old one: at most 6 dB up or 12 dB down, and never over
  full scale. ComfyUI keeps what it has made, so nothing is made twice. Without the
  table the new part keeps its own loudness.
* The swap tells the workflow how many frames the old video has. AAC sound runs on a
  little after the last picture, and that silence would be a gap in the next round.

Refused before the engine stops: a file that is no MP4, has fewer than 49 frames, has
no sound, or is stored on its side, as phones do.

To hand over fewer frames, change `49` in nodes 11 and 24 of `ltx-2.5-extend.json`, `48`
(one less) in node 51, and `length` in node 20 (old and new frames together). The old
frames and all frames must each be a multiple of 8, plus 1.

### What differs from a picture

* The request is checked before the engine stops: the workflow, its nodes, and
  that the picture is a PNG, JPEG or WebP file.
* Each video gets a new seed. The mp4 holds its workflow with that seed, so
  dropping the file into ComfyUI repeats it.
* The starting picture or video is copied into ComfyUI's `input` folder and removed again
  afterwards.
* A video that takes longer than `generate_wait_secs` is stopped in ComfyUI, and
  the engine comes back.

A video takes minutes (195 s for the Wan one on the RTX 5080), and two limits cover
the whole swap. Chats that wait in the
daemon get a `502` after its `hold_secs` (900). An agent's own limit for one tool
call may be shorter: in Hermes it is 300 s, so raise it for this server:

```yaml
mcp_servers:
  bloomery_swap:
    command: /home/brice/.local/share/bloomery/bin/bloomery-swap
    args:
      - --mcp
    timeout: 900
```

The MCP tool is `generate_video`, with `prompt` and, for a video from a picture,
`image` (its full path), or, to make a video longer, `extend` (the MP4's full path).
It makes one video per call.

## Configuration

Defaults match Brice's Linux PC. Override them in
`~/.config/bloomery/swap.toml` or with `BLOOMERY_SWAP_*` environment
variables.

The default engine is Basalt. Leave `[engine]` unset, or set
`kind = "basalt"`, to keep the current Basalt handoff.

```toml
[engine]
kind = "basalt"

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

Environment overrides: `BLOOMERY_SWAP_CONFIG`, `BLOOMERY_SWAP_ENGINE`,
`BLOOMERY_SWAP_BASALT_HOST`, `BLOOMERY_SWAP_BASALT_PORT`,
`BLOOMERY_SWAP_BASALT_LAUNCHER`, `BLOOMERY_SWAP_LLAMA_HOST`,
`BLOOMERY_SWAP_LLAMA_PORT`, `BLOOMERY_SWAP_LLAMA_LAUNCHER`,
`BLOOMERY_SWAP_OLLAMA_HOST`, `BLOOMERY_SWAP_OLLAMA_PORT`,
`BLOOMERY_SWAP_OLLAMA_MODEL`, `BLOOMERY_SWAP_COMFY_PORT`,
`BLOOMERY_SWAP_COMFY_DIR`, `BLOOMERY_SWAP_WORKFLOW`, `BLOOMERY_SWAP_LOCK`.

## Keep agents across a swap

An agent that is live in Basalt keeps its memory in the Basalt process, so
stopping Basalt loses it. Name the daemon in `swap.toml`, and the swap has it
save them first:

```toml
[daemon]
address = "127.0.0.1:8181"
# token = "..."   # only if the daemon's [http] token is set
```

Once the swap holds the lock, it calls the daemon's `POST /gpu/release`. The
daemon waits for a running reply, writes every live agent to disk, and
unloads any llama.cpp model it holds itself. Then direct chats drain and the
engine stops. Each agent loads back on its next request after the swap.

The wait for a running reply and for direct chats share `chat_wait_secs`. If
an agent can't be saved, the image is still made: the output's `agent_note`
(also in the MCP answer) names the agent and the reason, and that agent's
next request gets `410 agent_memory_lost` once. An agent whose tokens the
daemon has counts as saved even without an image: it reads them again.
`saved_agents` counts the agents that were live in the engine and that this
swap saved. An agent that
was paged out before is not counted: the daemon holds its image already, and
it survives the swap too. With one Basalt slot the count is therefore never
above 1. A running task holds the pager for one reply at a time, so its agent
is saved like any other, and the task goes on after the swap.

A saved agent is a file in `images/` under the daemon's `data_dir`, about
12 KB per token on Qwen4-35B-A3B with `int8` K/V: 1.5 GB at 131,072 tokens. It is
written and read a piece at a time, so neither a save nor a load needs free RAM for
the whole agent. A Basalt on the same machine that names a `state_dir` in its
geometry writes the file itself, once per save. Keep `data_dir` and that folder
(`~/.cache/basalt/native-sessions`) on the same disk, and not on a RAM disk such as
`/tmp`. An older Basalt works too, and needs the RAM it always needed.

When RAM or disk space is short, the save or the load is refused: a refused save
leaves the agent live, and a refused load leaves its file for the next request.

Without `[daemon]` the swap works as it did before. Remove the section to go
back.

## Select llama.cpp or Ollama

Set `[engine] kind` in `swap.toml`, or set `BLOOMERY_SWAP_ENGINE`.

For llama.cpp, the swap stops the `llama-server` process on the configured
port and starts it again from the launcher after ComfyUI finishes. The
listener command must contain `llama-server`, `llama.cpp`, or the optional
`match` string.

```toml
[engine]
kind = "llama.cpp"

[llama]
host = "127.0.0.1"
port = 8080
launcher = "/path/to/start-llama-server.sh"
log = "/tmp/llama-server.log"
match = "llama-server"
save_slots = true   # optional: keep conversation slots across the swap
```

With `save_slots = true` the swap keeps each passthrough conversation's KV
cache instead of losing it with the process. After in-flight chats drain and
just before the stop, it lists `GET /slots` and saves every slot with
`POST /slots/{id}?action=save` to `bloomery-swap-slot-{id}.bin`. Once the
restarted server answers `GET /health` with 200 (the model is loaded), it
restores each slot that held tokens with `action=restore`. This needs the
launcher to start `llama-server` with `--slot-save-path DIR`; without it the
server refuses the save, and the swap goes on as before and reports why in
its output's `slot_note`. The output's `restored_slots` counts what came
back. A swap that dies part-way and is finished by the restore watchdog
restarts the server but does not restore slots; their files stay in that
directory and the next swap overwrites them.

For Ollama, the swap leaves `ollama serve` running. It unloads the loaded
model with `keep_alive` 0 so the GPU is free, then loads that model again
after ComfyUI finishes. If `model` is omitted, the swap unloads and restores
whatever `/api/ps` reports.

```toml
[engine]
kind = "ollama"

[ollama]
host = "127.0.0.1"
port = 11434
model = "llama3.2"
```

`BLOOMERY_SWAP_ENGINE=llama.cpp` or `BLOOMERY_SWAP_ENGINE=ollama` selects the
same engines from the environment.

The saved workflow is ComfyUI's UI format. The tool injects the caller
prompt into node 5 (`TextEncodeQwenImage21`) and converts the graph to the
API prompt format before `POST /prompt`.

One swap runs at a time. The lock file is the same path the daemon watches
when it holds chat requests.

Before stopping or unloading the engine, the supervisor waits for an
in-flight chat to finish. The wait is bounded by `chat_wait_secs` (default
120) so a stuck request cannot block the swap forever. New chats that
arrive during the swap wait until the engine is back.

After the engine stops or unloads, the supervisor waits until that occupant
has released the card. Leftover desktop memory under `idle_vram_mib`
(default 4096) does not block ComfyUI. If the engine is still holding the
card, ComfyUI is not started. The limit stays configurable.

If the swap process dies after it stopped or unloaded the engine, a restore
journal beside the lock file records that the engine must come back. A
watchdog started with the swap, the daemon, and the next `bloomery-swap`
run all read that journal and restore the engine. If the engine was already
stopped before the swap, the journal does not ask for a restore. The
watchdog exits when that journal is cleared, so a long-lived MCP server
does not keep one idle watchdog per swap.

The journal is written with mode 0600. It is ignored with an error unless it
is a regular file that you own and only you can write. It records which
launcher the swap used, but a restore only runs the launcher named in the
restorer's own swap config. If the two differ, nothing is started and the
journal stays in place. The daemon reads `~/.config/bloomery/swap.toml`, so
put a custom launcher there. If you ran the swap with `--config`, its watchdog
uses the same file, and so can `bloomery-swap --config <path> --recover`.

Every restore path starts Basalt or llama.cpp in its own session and leaves
it running after the process that restored it exits. Closing
`bloomery-swap --mcp` or its process tree does not stop that restored
server. A later swap still finds Basalt or llama.cpp by its listen port and
can stop it. Ollama restore loads the model again and leaves `ollama serve`
running.

A cancel during ComfyUI generation, including an MCP
`notifications/cancelled` for the call, interrupts the in-flight
prompt and then restores the engine if the swap owes a restore.

`bloomery-swap` does not stop a ComfyUI process it did not start. If that
ComfyUI is still running after generation, the engine is left stopped or
unloaded and the swap reports the conflict. The generate_image result still
includes the image paths that were written. The restore journal stays in
place, so the engine comes back after ComfyUI is closed. Starting the
engine while that ComfyUI still holds the GPU is refused.

## Native `.basalt` models

Passthrough keeps Basalt as an external OpenAI server. A daemon built with
`--features basalt` can instead list a `.basalt` pack in `[models]`. Bloomery
starts or attaches to Basalt, loads the pack, and pages agent KV through
`/v1/native/sessions`. Boot-time assay still probes bloomery's own `/v1/probe`.

```toml
[models.qwen4]
path = "/models/Qwen4-35B-A3B-abliterated-NVFP4.basalt"
kv = "int8"
max_context = 65536
conversation_cache_mib = 0

[basalt]
bin = "basalt"
port = 8082
kv = "int8"
max_context = 65536
conversation_cache_mib = 0
```

Keep `conversation_cache_mib = 0` so Basalt does not park conversations
behind the pager. `[passthrough]` and `bloomery-swap` stay available and
unchanged.

Native `/v1/chat/completions` and other inference routes wait on the same
GPU-swap lock as passthrough. The default lock is `/tmp/bloomery-swap.lock`.
Set `[gpu_swap] lock_path` and `hold_secs` to override that shared wait.
When `[gpu_swap]` is omitted, native mode inherits `[passthrough] lock_path`
and `hold_secs`. `GET /status`, `GET /v1/models`, and `GET /health` stay
responsive during a swap. After Basalt restarts, an agent that was live in it
reads its conversation again with its next request, from the list of tokens
the daemon keeps. That takes as long as a prompt of that length. A Basalt that
does not name `tokens` in the `infer` list of its geometry gives no such list.
There the agent's next request answers `410 agent_memory_lost` once, and the
one after it starts empty. Suspended agents load back from their saved image,
and chats without an agent header are not affected.

Agents outlive the daemon as well, whether it, Basalt or both were stopped or
killed, and in any order. Stop the daemon before Basalt where you can choose:
it then saves every agent, and they load back instead of being read again.

Restart the daemon whenever you change the Basalt version. Basalt refuses an
image that a version with another image format saved. An agent whose image is
refused reads its tokens again too, or starts empty without them. Both are
said only in the journal.

A Basalt whose engine crashed or was unloaded still answers, without a model.
The next native request has it load the model, under the swap lock, so a swap
asked for meanwhile is told that the GPU is busy. A Basalt that is not running
at all stays that way, in case you stopped it to have the GPU. To have a
request start it with `swap.toml`'s launcher instead:

```toml
[gpu_swap]
start_basalt = true
```

A request looks at the lock again when its turn on the pager comes, since a
swap may have begun while it queued. The boot probes and the start of a task
wait the same way, and a task that is already running looks again before each
of its steps.

A daemon that runs llama.cpp models in its own process waits on the same
lock, with the same settings. A request that waits longer than `hold_secs`
answers `502` with the code `gpu_swap_timeout` (`basalt_unavailable` in
native Basalt mode). One that set `X-Bloomery-Max-Wait-Ms` gives up when that
is over, with `503 queue_timeout`, and one whose client left ends at once. Only
what manages agents and models is then still done: a `DELETE` waits out the
swap. A Basalt that is being brought back for such a request goes on loading.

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

Point `base_url` and `model` at the same engine `bloomery-swap` uses.
llama.cpp OpenAI traffic uses `http://127.0.0.1:8080/v1` and the model name
the client sends. Ollama OpenAI traffic uses `http://127.0.0.1:11434/v1`
and the Ollama model name, for example `llama3.2`.

`GET /v1/models` and `POST /v1/chat/completions` for the configured model go
to that engine. The request body and response body are not rewritten.
Streaming SSE is copied as it arrives, and the passthrough finishes the
client response when the engine finishes the stream. After that response
ends, the daemon closes the client connection, including HTTP/1.1
keep-alive clients. Other bloomery model names keep the existing pager
path.

Basalt and llama.cpp also answer read endpoints at the origin root. With
passthrough enabled, bloomery forwards `GET /health`, `GET /props`,
`GET /slots`, and `GET /metrics` to the configured host. Those paths are
sent to the engine host root, not under `/v1`. Bloomery keeps its own
routes, including `GET /status`. These read endpoints do not wait behind a
held or in-flight chat. If the engine is down during a swap, they report
that promptly.

Held chats waiting for a swap, and chats forwarded to the engine, do not
keep later requests such as `GET /status` waiting. Chat forwards stay serialized so the engine still handles one chat
at a time. While a swap holds the lock, chats wait even if Ollama is still
listening.

Start:

```bash
bloomery-daemon --config ~/.config/bloomery/daemon.toml
```

### Tools beside a native model

Native `/v1` does not implement tool calling and refuses such requests with
400. Hermes sends its tools on every turn, so a native daemon refuses all of
them. To serve both, keep `[models]` and add:

```toml
[passthrough]
enabled = true
tools_only = true
base_url = "http://127.0.0.1:8081/v1"
model = "Qwen4-35B-A3B"   # the native model's name
```

Only chats for `model` that use tools are then forwarded: `tools`,
`functions`, a tool choice, or tool calls and results in the history. They
wait for a GPU swap as other forwarded chats do. All other requests stay on
the pager. A forwarded chat is not budgeted or limited to the pager's window.
A request with an `X-Bloomery-Agent` header is never forwarded, so its tools
are still refused.

To send Basalt every chat for `model` that names no agent, write
`chats_only = true` in place of `tools_only = true`. Those chats then stream,
stop when the client stops, and use everything Basalt offers. A chat without
tools is sent with thinking off, as bloomery answers it natively, unless it says
what it wants (`enable_thinking`, `reasoning_effort` and the like). A chat with
tools is sent as it came, so Basalt lets the model think. All of them leave the
pager's token budgets, and an agent named in the header works as before. To
undo it, put `tools_only = true` back and restart the daemon.

Each forwarded chat leaves one row in `journal/forwarded.jsonl` in the data
directory: the model, the status, the token counts when Basalt gave them, how
long it took, and what went wrong if anything did. It holds none of the text.

The boot probe's chats stay in bloomery with either setting, because the probe
measures how bloomery answers. Only its tool-calling tasks are forwarded, so the
profile records what Basalt does with tools. The probe calls `/v1/probe`, which
is how bloomery knows its requests.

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

This is the setup of that day: pictures only, and no agents to save. These results are recorded in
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
