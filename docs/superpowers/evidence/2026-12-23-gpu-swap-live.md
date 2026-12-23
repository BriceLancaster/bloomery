# GPU swap and Basalt passthrough: live run on the RTX 5080 (2026-12-23)

**Date:** 2026-12-23.
**Box:** RTX 5080.
**Code:** master after [PR #38](https://github.com/BriceLancaster/bloomery/pull/38).

This note records the live results from that run. Operator notes for the
same setup are in [GPU swap and Basalt passthrough](../../gpu-swap.md).

## Results

* `bloomery-swap` with default settings stopped Basalt, generated an image
  in ComfyUI, stopped ComfyUI, and restored Basalt in 15.2 seconds.
* The Hermes basalt profile now points at `http://127.0.0.1:8181/v1`. Chat
  through bloomery reached Basalt. Hermes called `generate_image` through
  `bloomery-swap --mcp` and an image swap completed in about 27 seconds,
  with Basalt restored afterward.
* Streaming through the passthrough closes after `data: [DONE]`, including
  plain curl over HTTP/1.1.

## Installed setup

Binaries:

* `/home/brice/.local/share/bloomery/bin/bloomery-daemon`
* `/home/brice/.local/share/bloomery/bin/bloomery-swap`

Daemon config: `/home/brice/.config/bloomery/daemon.toml` with
`data_dir = "/home/brice/.local/share/bloomery/data"`, port 8181, and
passthrough to `http://127.0.0.1:8081/v1` for `Qwen4-35B-A3B`.

`/home/brice/bin/hermes-with-basalt.sh` starts `bloomery-daemon` when 8181
is free and stops bloomery on Hermes desktop exit only if that launcher
started it. Basalt start and stop behavior is unchanged.

Hermes basalt profile MCP entry:

```yaml
mcp_servers:
  bloomery_swap:
    command: /home/brice/.local/share/bloomery/bin/bloomery-swap
    args:
      - --mcp
```
