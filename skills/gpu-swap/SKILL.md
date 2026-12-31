---
name: gpu-swap
description: Use when generating images or videos with bloomery-swap, configuring ~/.config/bloomery/swap.toml, calling generate_image or generate_video through bloomery-swap --mcp, forwarding Hermes chat through bloomery-daemon on 127.0.0.1:8181, or recovering a leftover GPU restore with --recover.
---

# GPU swap

`bloomery-swap` hands the GPU from the local inference engine to ComfyUI, generates images or a video, then restores that engine. Basalt is the default engine. The same tool can target llama.cpp or Ollama. Longer operator notes are in `docs/gpu-swap.md`.

## Build

```bash
cargo build -p bloomery-swap --release
cargo build -p bloomery-daemon --release
```

Release binaries are `target/release/bloomery-swap` and `target/release/bloomery-daemon`. A daemon built without `--features llama` can still serve passthrough when `[passthrough] enabled = true`. That is the right build for the 16 GB card: it does not load a second model beside the chosen engine. A passthrough-only boot must leave `[models]` empty.

On Brice's PC the installed binaries are `/home/brice/.local/share/bloomery/bin/bloomery-swap` and `/home/brice/.local/share/bloomery/bin/bloomery-daemon`.

## Configure

Defaults match Brice's Linux PC. Override them in `~/.config/bloomery/swap.toml`, with `--config <path>`, or with `BLOOMERY_SWAP_*` environment variables. `BLOOMERY_SWAP_CONFIG` selects the file. If `XDG_CONFIG_HOME` is set, the default file is `$XDG_CONFIG_HOME/bloomery/swap.toml`.

Leave `[engine]` unset, or set `kind = "basalt"`, to keep the Basalt handoff. `kind` also accepts `llama.cpp` and `ollama`. The aliases `llama-cpp` and `llamacpp` select llama.cpp.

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

To keep the memory of bloomery's agents across a swap, name the daemon too:

```toml
[daemon]
address = "127.0.0.1:8181"
```

llama.cpp is stopped and started again from its launcher. Set `[llama] launcher`. The default launcher path is empty, so restore fails without it. Default port is `8080`. The listener command must contain `llama-server`, `llama.cpp`, or the optional `[llama] match` string (default `llama-server`).

```toml
[engine]
kind = "llama.cpp"

[llama]
host = "127.0.0.1"
port = 8080
launcher = "/path/to/start-llama-server.sh"
log = "/tmp/llama-server.log"
match = "llama-server"
```

Ollama stays running. The swap unloads the loaded model with `keep_alive` 0, then loads that model again afterward. Default port is `11434`. If `[ollama] model` is omitted, the swap unloads and restores whatever `/api/ps` reports. If `ollama serve` is not listening, restore needs `[ollama] launcher`.

```toml
[engine]
kind = "ollama"

[ollama]
host = "127.0.0.1"
port = 11434
model = "llama3.2"
```

Environment overrides: `BLOOMERY_SWAP_CONFIG`, `BLOOMERY_SWAP_ENGINE`, `BLOOMERY_SWAP_BASALT_HOST`, `BLOOMERY_SWAP_BASALT_PORT`, `BLOOMERY_SWAP_BASALT_LAUNCHER`, `BLOOMERY_SWAP_LLAMA_HOST`, `BLOOMERY_SWAP_LLAMA_PORT`, `BLOOMERY_SWAP_LLAMA_LAUNCHER`, `BLOOMERY_SWAP_OLLAMA_HOST`, `BLOOMERY_SWAP_OLLAMA_PORT`, `BLOOMERY_SWAP_OLLAMA_MODEL`, `BLOOMERY_SWAP_COMFY_PORT`, `BLOOMERY_SWAP_COMFY_DIR`, `BLOOMERY_SWAP_WORKFLOW`, `BLOOMERY_SWAP_LOCK`.

`BLOOMERY_SWAP_ENGINE=llama.cpp` or `BLOOMERY_SWAP_ENGINE=ollama` selects the same engines from the environment.

## Daemon passthrough and Hermes

Start the daemon with a config file. `--config` is required. Default daemon port is `8181`.

```bash
bloomery-daemon --config ~/.config/bloomery/daemon.toml
```

Sample passthrough-only daemon config:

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

With `[passthrough] enabled = true`, Hermes talks to `http://127.0.0.1:8181/v1`. Point `base_url` and `model` at the same engine `bloomery-swap` uses:

* Basalt: `http://127.0.0.1:8081/v1`, model `Qwen4-35B-A3B`
* llama.cpp: `http://127.0.0.1:8080/v1`, and the model name the client sends
* Ollama: `http://127.0.0.1:11434/v1`, and the Ollama model name, for example `llama3.2`

`GET /v1/models` and `POST /v1/chat/completions` for the configured model are forwarded unchanged. Basalt and llama.cpp read endpoints `GET /health`, `GET /props`, `GET /slots`, and `GET /metrics` are forwarded to the engine host root. If a swap holds the GPU lock, chat requests wait until the engine is back. Read endpoints do not wait behind that lock. Default `hold_secs` is 900. The daemon `[passthrough] lock_path` must match the swap lock, default `/tmp/bloomery-swap.lock`.

Native `[models]` Basalt mode uses the same wait. `[gpu_swap] lock_path` and `hold_secs` override the shared lock settings. When that table is omitted, native mode inherits the `[passthrough]` values, including the default lock path when passthrough is off. Native `GET /health` answers locally. After a swap restarts Basalt, an agent whose session is gone gets a new one that reads its tokens again. Only an agent without a token list is told once that its memory is lost (`410 agent_memory_lost`).

Register the swap as a stdio MCP server:

```yaml
mcp_servers:
  bloomery_swap:
    command: /home/brice/.local/share/bloomery/bin/bloomery-swap
    args:
      - --mcp
```

The MCP tool name is `generate_image`, and `generate_video` appears beside it when videos are set up. `generate_image`'s arguments are `prompt` (string) or `prompts` (array of strings). Its description is: swap the GPU from Basalt, llama.cpp, or Ollama to ComfyUI, generate one or more images, then restore that engine.

## Run a swap

```bash
bloomery-swap --prompt "a red bicycle on a wet street"
```

Several images can share one handoff:

```bash
bloomery-swap --prompt "a red bicycle" --prompt "a blue boat"
```

Stdout is one JSON object. Keep the field name `restored_basalt` for every engine:

```json
{"images":["/home/brice/AI/ComfyUI/output/qwen21/qwen_00001_.png"],"restored_basalt":true}
```

`restored_basalt` is true when the chosen engine was running before the swap. The field name stays `restored_basalt` for llama.cpp and Ollama as well.

## Make a video

```bash
bloomery-swap --video --prompt "a red fox trots through fresh snow"
bloomery-swap --video --prompt "it looks up at the camera" --image /home/brice/fox.png
bloomery-swap --video --prompt "it runs off into the trees" --extend /home/brice/fox.mp4
```

```json
{"videos":["/home/brice/AI/ComfyUI/output/video/ltx-2.5-text_00001_.mp4"],"restored_basalt":true}
```

Videos need `[video.text]` (from a prompt), `[video.picture]` (from a prompt and a picture) or `[video.extend]` (makes a finished video longer) in `swap.toml`, each with `workflow` and `prompt_node_id`, plus `image_node_id` for the picture or `video_node_id` for the video. `[video.extend.sound]` names the nodes by which the swap makes the new part as loud as the old one. Use API-format workflows. Ready ones are in `crates/bloomery-swap/workflows`; `docs/gpu-swap.md` has the setup.

The MCP tool is `generate_video`: `prompt` (string) and optionally `image` (the full path of a PNG, JPEG or WebP) or `extend` (the full path of an MP4), not both. It is listed only when `swap.toml` sets up a video workflow. It makes one video per call and answers with `videos`. A call takes minutes, so the client's tool limit has to allow it: `timeout: 900` under the server in Hermes, whose default is 300 s.

Describe the whole scene in the prompt: the action, the camera, and the sound, with how loud it is. For a picture or a video to extend, describe what happens next and not what is already there.

To make a video longer, pass its path as `extend`. The answer is a new file with the whole old video and about 5 more seconds; the old file stays. To go on again, pass that new file. The MP4 needs sound and at least 49 frames.

## Operating rules

* One swap runs at a time. A second swap fails with `another GPU swap is already running`.
* Before stopping or unloading the engine, wait for an in-flight chat to finish. The wait is bounded by `chat_wait_secs` (default 120). If the chat is still running after that wait, the swap continues. New chats that arrive during the swap wait until the engine is back.
* After the engine stops or unloads, wait until that occupant has released the card. Leftover desktop memory under `idle_vram_mib` (default 4096) does not block ComfyUI. If the engine is still holding the card, ComfyUI is not started.
* Do not stop a ComfyUI process the user opened. If that ComfyUI is still running after generation, the engine is left stopped or unloaded and the swap reports the conflict. The CLI may print JSON with `images`, `restored_basalt: false`, and `error`. MCP returns `isError` and still includes any image paths already written. Close ComfyUI, then recover. Starting the engine while that ComfyUI still holds the GPU is refused.
* Restore the engine after success, generation failure, or cancel. A cancel during ComfyUI generation, including MCP `notifications/cancelled` for the call, interrupts the in-flight prompt and restores the engine if the swap owes a restore. `SIGINT`, `SIGTERM`, and `SIGHUP` also interrupt the swap.
* If the swap process dies after it stopped or unloaded the engine, a restore journal beside the lock file records that the engine must come back. A watchdog, the daemon, and the next `bloomery-swap` run all read that journal. An operator can also run `bloomery-swap --recover`. Stdout is `{"restored_basalt":true}` when a restore ran, or `{"restored_basalt":false}` when nothing was owed.
* If the engine was already stopped before the swap, the journal does not ask for a restore.
* A restored Basalt or llama.cpp process is started in its own session and keeps running if `bloomery-swap --mcp` exits. Ollama restore loads the model again and leaves `ollama serve` running.

## Common mistakes

* Inventing flags. The operator CLI accepts `--prompt`, `--video`, `--image`, `--extend`, `--mcp`, `--recover`, `--config`, `--help`, and `-h`.
* Selecting llama.cpp without `[llama] launcher`.
* Pointing daemon passthrough at a different engine than `swap.toml`.
* Starting Basalt, llama.cpp, or Ollama while a user-opened ComfyUI still holds the GPU.
* Renaming `restored_basalt`. Callers still read that field.
