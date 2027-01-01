# bloomery

An operating layer for local LLMs that treats the model endpoint as
**unreliable hardware**: something to be probed, budgeted, and
admission-controlled before it is trusted with work. The thesis comes from
measurements in three sibling repos, not from taste: serving layers silently
front-truncate oversized prompts and answer confidently about whatever
survived; a daemon can return HTTP 200s that break its own protocol, and that
failure can be gone two days later on the same unrestarted process; "context
length" is geometry, not configuration: KV cost per token spans **14×** across
real 7–8B blobs, so a 32k window costs 1.75 GB on one model and 25 GB on
another. Every one of those failures lives in the serving daemon and the agent
harness. None live in the kernel, the drivers, ext4, or TCP.

So bloomery rewrites the layers that were measured lying and rents the ones
that never did: a Rust system that owns the path from GPU to agent (serving substrate, pager, scheduler, budgets, contracts,
journal) on top of a Linux kernel treated as firmware. It is not an
orchestration product. Those assume the endpoint is honest and capable. bloomery assumes neither and
measures both. It runs llama.cpp inside its own process, or drives a
[Basalt](docs/gpu-swap.md) server and pages that server's sessions itself. It
can also stand in front of Basalt, llama.cpp or Ollama and only forward their
chats; none of the paging or measuring below applies to a forwarded chat.
The full design, its nine laws and the failure each one was bought with are in
[docs/superpowers/specs/2026-08-14-bloomery-design.md](docs/superpowers/specs/2026-08-14-bloomery-design.md).

**Status (2026-12-31): working, and in use on one machine with a 16 GB card.**

* **Built and on by default:** the daemon loads a GGUF through llama.cpp or a
  `.basalt` pack through native Basalt, pages agents in and out of VRAM,
  serves a native API and an OpenAI-compatible one, and journals every
  decision. Agents survive a restart, a crash of the engine and a GPU swap.
* **Built and off until configured:** the [task loop](#task-loop-phase-2b2c-p3)
  with its [capability grants](#capability-grants-phase-2c-p2) and
  [codec gate](#codec-gate-phase-2b2c-p4) (`tasks_enabled`), the memory organ
  (`[memory]`), forwarding to another engine (`[passthrough]`), and the
  [GPU swap](docs/gpu-swap.md) that lends the card to ComfyUI for images and
  videos.
* **Not built:** the last phase of the August design (its policy plane,
  semantic store and appliance boot).

The pre-registered kill gate for the process model, **G2, passed** on
llama.cpp: p95 warm agent switch **32 ms** against a 2000 ms ceiling and p95
cold switch **862 ms** against 5000 ms, 56 samples per class on real hardware,
with a page-cache caveat that matters and is quantified in the evidence. Those
switches happened because the run supplied residency pressure the *other* way:
the pager's unmeasured-VRAM mode, which caps residency at one resident agent.
The planner of that day charged KV alone, so with a measured budget it would
have placed every agent and evicted none. Weights have since spent from the
same budget, and the pager has been driven to evict under a natural measured
budget; that run is
[recorded separately](docs/superpowers/evidence/2026-08-14-2a-natural-pressure.md)
and is **not** a re-read of G2, which stands exactly as published. On Basalt,
where every switch goes through the disk, the same limit was
[met on 2026-12-31](docs/superpowers/evidence/2026-12-31-g2-basalt-disk-switch.md):
p95 63 ms for short agents and 1849 ms at 43,985 tokens. See
[Honest limits](#honest-limits) before believing anything else.

## What works

* **Computed windows, never configured ones.** `usable = min(training_ctx,
  (free_vram − weights − overhead − ctx_overhead) / kv_per_token, user_cap)`,
  and every agent is told which term bound it. GGUF geometry is parsed from
  the file. On native Basalt the largest context it was started with counts too (`engine_window`).
* **A real pager.** Deterministic residency planning against a measured VRAM
  budget *before* anything is allocated, `avail = budget − overhead −
  Σ loaded weights − Σ resident reservations`, where a context's reservation is
  its KV cache *plus* the runtime buffers llama.cpp allocates beside it, so
  everything that occupies VRAM spends from one pool, or, when the
  probe reports unmeasured, against a documented cap of one resident agent,
  journaled as a degradation; priority eviction with the arithmetic
  printed on refusal; KV images that round-trip through a RAM tier and an NVMe
  spill tier, tagged with a full-file model digest so a changed model
  invalidates them into a cold start instead of a corrupt restore.
* **Equal-priority peers time-share instead of starving.** Eviction still
  requires a *strictly* lower-priority idle resident (the planner is
  unchanged and deterministic), but a refusal between equal-priority peers
  that has waited out `time_share_quantum_secs` (default 30 s) is retried as
  an eviction of the least-recently-used peer, journaled as
  `evict_timeshare(waited_Nms)`.
* **A line for the model, in a set order.** One reply is made at a time.
  Suspending, resuming, removing and unloading go first, then replies by
  priority, the highest first, and equal ones in the order they came. A reply
  has its agent's priority, or `default_priority` without an agent, or what the
  request says in `X-Bloomery-Priority` (0 to 255), which changes its place in
  line and nothing about room on the card. After 15 minutes a reply gives up
  (`503 queue_timeout`), sooner with `X-Bloomery-Max-Wait-Ms`, and with 64 in
  line the next one is refused (`503 queue_full`). Nothing was done for either,
  so it can be sent again. The request's own limit also covers the wait for a
  GPU swap. A steady stream of higher priorities can keep a low
  one waiting until it gives up. `/status` shows the line under `queue`.
  Reading `/v1/models`, making an agent and starting a task never stand in it:
  they wait for the running reply at most.
* **A substrate that cannot lie about token counts.** llama.cpp via
  `llama-cpp-2`, per-sequence `state_seq_*_ext` save/restore, prompt and
  completion counts derived from vectors this process built. A reply without
  stats is a `ContractViolation`, charged to nobody's budget.
* **Refusals, never truncation.** Oversized prompts come back as `413` with
  the token arithmetic; unplaceable agents as `409` with bytes needed, free and
  reclaimable; exhausted budgets as `402`.
* **An engine crash costs time, not memory.** A native Basalt agent's live
  memory is in the engine process and dies with it. bloomery keeps the list of
  tokens each agent holds, and the agent's next request reads them again,
  which takes as long as a prompt of that length. The same list stands in for
  an image that could not be saved or will not load. Where there is no list,
  with an older Basalt or after a reply whose end was lost, the memory is lost
  and said to be, once: that agent's next request is refused with `410
  agent_memory_lost`, and the one after it starts empty on the same id, window
  and budget. Its reservation is free at once, and `DELETE` always works.
  Suspended agents keep their images.
* **A refusal says what would have worked.** The `409` also carries
  `max_placeable_tokens`: the largest window that would place right now, so
  recovery is a re-ask with `window_cap` rather than a guess. `0` is a real
  answer and a different one. It means no window helps, because the blocker
  is a model's weights or a resident sibling, not the context size. `null`
  means no window is advisable at all (an unmeasured VRAM budget makes the
  refusal residency-count-shaped rather than byte-shaped), never a confident
  zero for a number nobody computed. On a llama.cpp model whose config sets
  `allow_q8_0_kv = true`, the `409` for an f16 agent also carries
  `max_placeable_tokens_q8_0`, the same advice for a q8_0 KV cache (34 bytes
  per 32 elements, about half of f16), and `POST /agents` takes
  `"kv_cache": "q8_0"` so the caller can re-ask with it. A model that does not
  allow q8_0 answers such a request with `422 kv_cache_unavailable`.
* **A refusal says when waiting would work.** The `409` also carries
  `retry_after_ms`, and a `Retry-After` header in whole seconds, when the
  pager's own rules will free room for the same window by themselves: the
  equal-priority time-share's quantum still to run, or a held agent's hold
  still to lapse. `null` means waiting alone will not help. `/v1` sends the
  same `Retry-After` on its `503 residency_refused`.
  Calls without an agent header share one wait per model, so one that comes
  back after `Retry-After` is not made to wait again. The same rules share
  out Basalt's session slots: an agent beyond the last slot waits its turn.
* **Boot-time POST.** The daemon probes *itself* with [assay](https://github.com/bricelancasterwcp-sudo/assay)
  and attaches the resulting capability profile, so admission can be gated on a
  measured verdict rather than a promise.
* **A swap candidate is answered, not guessed.** `POST
  /models/{m}/swap-candidate` takes `{"gguf_path": …}` and asks whether that
  candidate **covers** what `{m}`'s blessed baseline says `{m}` was relied on
  for: a one-directional comparison of the candidate's freshly probed profile
  against the floor, run as `assay cover` and read through its four exit codes
  (`0` covered, `1` not covered, `2` refused, `3` incomplete; an unmeasured
  floor cell is never a pass). The probe holds VRAM for ~10 minutes, so the
  POST answers `202` and `GET /models/{m}/swap-candidate` carries the verdict,
  the exit code, both digests and the retained profile path. One candidate at a
  time, no queue. **Advisory**: nothing blocks and nothing auto-swaps. The
  verdict is evidence, journaled, and config stays the operator's. The whole
  flow is driven in the suite through injected probe and cover seams (no
  python, no assay, no GPU), and **live-verified end-to-end 2026-08-20**: a
  real candidate reached a real `covered` verdict, weak by construction
  (34/34 quick-mode cells within noise, silent on G4/G5), against the
  standing baseline:
  [the evidence](docs/superpowers/evidence/2026-08-20-swap-candidate-live-2.md).
  **On a tier where the candidate cannot fit beside the resident model,
  unload first.** The pager charges every loaded model's weights to one
  budget, and a probe, which takes minutes, does not make it unload the model
  in use, so the candidate's probe requests are
  refused (`503 residency_refused` on `/v1`) and the job lands as an `infra:`
  report rather than a verdict. `POST /models/{m}/unload`, then the
  swap-candidate POST, is the operator flow, measured live, same evidence
  doc.
* **A memory organ (config-off by default).** An exact-repeat episodic store:
  a task that ends `done` with a landed patch and a passing granted run mints
  an episode; a byte-identical repeat (same goal, same pre-touch file bytes,
  grant-gated) gets the prior evidence injected into its prompt; strangers and
  drifted workspaces get silence; every outcome is journal-stamped, and every
  frozen instrument runs memory-off. `[memory] enabled = true` to turn on;
  operator surface `GET /memory` + `DELETE /memory/{id}` + a `/status` block.
  Design: `docs/superpowers/specs/2026-08-26-memory-organ-design.md`; live
  acceptance: `docs/superpowers/evidence/2026-08-26-memory-organ-acceptance.md`.
* **Two HTTP surfaces.** A native API (`/agents`, `/agents/{id}/infer`,
  `/suspend`, `/resume`, `/budget`, `DELETE /agents/{id}`, `/agents/clear`,
  `/agents/{id}/task`, `/models/{m}/unload`, `/models/{m}/bless`,
  `/models/{m}/unblock`, `POST`/`GET /models/{m}/swap-candidate`,
  `POST /gpu/release`, `GET /memory`, `DELETE /memory/{id}`, `/health`,
  `/status`) and an OpenAI-compatible shim
  (`GET /v1/models`, `POST /v1/chat/completions`). `/v1/chat/completions`
  applies sampling options on native Basalt and on llama.cpp, and takes one
  `stop` string. Without a `temperature` a reply is always made of the
  likeliest tokens. On llama.cpp the penalties count the tokens of the reply
  and not those of the prompt. An option that would not be applied is a `400`
  that names it. The one exception is a `temperature` on a Basalt too old to
  sample: it is accepted, since clients send one by habit. On llama.cpp
  `response_format` takes `json_object` and `json_schema`: a grammar holds the
  reply to them, the one exception to never forcing one, and only for a
  client that asks. A schema with a keyword the grammar cannot express, such
  as `minimum` on a number, is a `400` that names it. The model is not shown
  the schema, so say in a message what you want, and a reply that reaches
  `max_tokens` ends in the middle of its JSON. A `seed` fixes the
  draws and not the engine's arithmetic: with experts in RAM, Basalt moves
  them to the card as it works, and a reply with the same seed (or with no
  sampling at all) can differ until that has settled. To compare replies,
  start Basalt with `--reproducible --adapt-swaps 0`, for that comparison
  only: it runs slower, and the boot check can report the difference as
  drift. The boot probe is always answered greedily. Chats go out in the
  model's own format, with thinking off, and the response says
  `X-Bloomery-Template: model`; control tokens written inside a message are
  passed on as plain text.
  Native Basalt renders its template. For llama.cpp the format is the
  template in the GGUF, as far as llama.cpp's own engine knows it, or ChatML
  when the file has no template but has ChatML's tokens. A chat there first
  ends the agent's last reply, which llama.cpp leaves open. A model with
  neither gets a plain `role: content` prompt
  (`X-Bloomery-Template: fallback`): turns it leaks in that format are
  stripped from the reply, and a reply without a word is a `422`
  (`empty_reply`) whose message the agent does not keep. EOS tokens such as
  `<|endoftext|>` are stripped in both. With `stream: true` both `/v1`
  and `/agents/{id}/infer` send the reply while it is made: `/v1` in
  OpenAI's events, `infer` as `{"text"}` pieces and a last
  `{"done": true}` with the counts. A `.basalt` pack can also sit
  in `[models]` and load through the native
  Basalt substrate (`--features basalt`), with KV suspend and resume owned
  by the pager. Native inference waits on the GPU-swap lock, and
  `GET /health` answers in native mode.
  When `[passthrough]` is
  enabled, those two routes for the configured model are forwarded
  to Basalt, llama.cpp, or Ollama unchanged, including streaming SSE.
  Basalt and llama.cpp read endpoints
  `GET /health`, `GET /props`, `GET /slots`, and `GET /metrics` are
  forwarded as well. Those read endpoints answer without waiting behind a
  held or in-flight chat. Bloomery keeps its own routes, including
  `GET /status`. Held or forwarded chats do not keep other requests
  waiting. See
  [GPU swap and inference passthrough](docs/gpu-swap.md) and
  [the live evidence](docs/superpowers/evidence/2026-12-23-gpu-swap-live.md).
* **A GPU swap tool.** `bloomery-swap --prompt "..."` waits for an in-flight
  chat, frees the GPU from Basalt, llama.cpp, or Ollama, runs ComfyUI,
  restores that engine, and prints the image paths as JSON. With `--video` it
  makes a video instead, from a prompt, from a picture (`--image`), or as the
  next part of a finished video (`--extend`); that needs a workflow in
  `swap.toml`. With `[daemon]` set there, bloomery's agents are saved first
  and keep their memory. The default engine is
  Basalt. Select llama.cpp or Ollama with `[engine] kind` in `swap.toml`.
  llama.cpp is stopped and started again. Ollama stays running and unloads
  the model, then loads it again. The supervisor runs outside the engine.
  A restored Basalt or llama.cpp process keeps running if the swap process
  or the MCP server exits. If the swap dies after freeing the GPU, the
  restore journal brings the engine back. A cancel during ComfyUI
  generation interrupts that prompt and restores the engine when the
  swap owes a restore. A ComfyUI the user opened is left running, and
  the engine is not restored while that ComfyUI still holds the GPU. Hermes
  can call the same binary as a CLI or as `bloomery-swap --mcp`. The GPU
  swap tool and Basalt passthrough were live-verified on the RTX 5080 on
  Dec 23, 2026, with pictures. Agents can follow the
  [GPU swap skill](skills/gpu-swap/SKILL.md).
* **A journal you can replay.** Every boot writes `boot-<ts>.jsonl`; every
  admission, decision, paging op, refusal and degradation is a line in it, and
  every row carries its writer's wall-clock stamp (`epoch_ms`) so a row can be
  correlated with clocks *outside* the journal: GPU sample logs, daemon
  stderr, an operator's notes. The stamp is the append instant (a row with a
  `duration_ms` spans roughly `epoch_ms − duration_ms` to `epoch_ms`) and is
  wall clock, not monotonic. File order is the row order. Rows written
  before 2026-08-20 predate the stamp; they replay unchanged. The G2 numbers
  above are computed from nothing else. See
  [the evidence](docs/superpowers/evidence/2026-08-14-g2-agent-switch.md), whose
  journals are committed beside it.

## Honest limits

The limits known today, none hidden:

* **The VRAM budget is a static boot-time read.** Free VRAM is still a
  one-shot sample taken at boot. The pager subtracts its own weights and
  contexts from that number (reservation accounting) and never re-reads
  driver free, because a live free read already excludes what the pager
  allocated and subtracting residents from it would double-count. Driver
  used is sampled once at boot and again at admission, and only to compute
  the external residual (driver used minus bloomery's own process GPU
  memory). Boot occupancy is already reflected in the free budget, so the
  fit decision uses post-boot growth (`external` minus the boot external
  sample), plus current charges, plus the new demand. Bloomery's own
  post-boot GPU memory is not external growth. A missing or
  self-contradictory used sample stays unmeasured (`None`, never zero) and
  caps residency at one agent. Growth spends the configured overhead margin
  first; beyond that it shrinks the room agents are planned into. Residents
  can still be evicted to make room, and a request that does not fit even
  then is refused with the arithmetic.
* **A model in use keeps its weights.** Weights spend from the same budget KV
  does. When evicting agents does not make enough room for a request, llama.cpp
  models that nobody is using are unloaded, the least recently used first and
  as few as it takes; they load again when they are next asked for. A model
  counts as used while one of its agents is on the card at the priority of the
  request or a higher one, so agents of the same priority on two models do not
  take turns: suspend or delete one of them. `pinned = true` spares a model, and
  `unload_idle_models = false` all of them. On `/v1` two models that fit side by
  side stay loaded, each with a smaller window, until a chat needs more.
* **A `/v1` chat takes the room beside the agents, if that is enough for its
  messages and `max_tokens`.** No agent is moved for it then. A chat that needs
  more asks for theirs: agents of a lower priority go at once, one of the same
  priority after `time_share_quantum_secs`, and until then the answer is a `503`
  that says when to come back. So a `max_tokens` that is far larger than the
  reply costs a chat its place beside agents.
* **The per-context runtime reservation is measured after the first context,
  configured before it.** A llama.cpp context costs more than its KV cache: on
  this box, at `n_ctx = 16384`, a 896 MiB KV cache came with a 304 MiB Vulkan
  compute buffer and a 30 MiB host buffer. With the `llama` feature the
  substrate reads the GPU's free memory (llama.cpp's own
  `ggml_backend_dev_memory`) on either side of each context's allocation, and
  from then on the pager charges that model and window what the device
  actually lost (journaled as `ReservationMeasured`, never below the KV
  formula). The **first** context of a model and window is still placed
  against the configured `ctx_overhead_mib` (default 384, derived from
  [this excerpt](docs/superpowers/evidence/2026-08-14-2a-daemon-log-excerpt.txt)),
  and so is every context on a substrate that measures nothing (Basalt, a
  CPU-only build). Setting it too low is how the
  [2a natural-pressure run](docs/superpowers/evidence/2026-08-14-2a-natural-pressure.md#attempt-1--aborted-oom-and-the-accounting-gap-it-found)
  OOM'd a GPU the planner believed had room; with measurement on, only that
  first context can still be under-charged. The reading is a free-memory
  delta, so another process allocating at the same instant can skew it.
* **The per-model weights charge is derived once, then declared with headroom.**
  The `weights_vram_mib` field (spec §2–§5) declares an upper bound on a model's
  VRAM charge; the effective charge is `min(declared, measured_weights_bytes)`.
  Declared absent means the file's full measured weight, or on native Basalt
  what the engine says it put on the card. The declared value is
  derived once per model according to spec §5's procedure: (1) Load the model once
  at the chosen `n_gpu_layers` (a scratch data_dir with `allow_unprofiled` is
  fine); (2) read llama.cpp's buffer-size log lines and the nvidia-smi delta;
  (3) declare `weights_vram_mib` with headroom above the observed number;
  (4) commit the log excerpt as evidence. The **active value is configured, not
  measured per run**, and bloomery never reads it back from the substrate, so a
  different model, hardware, or offload strategy can need a different number.
  Like `ctx_overhead_mib`, the declared value, when present, is used by placement
  budget and the window law's VRAM term (one value, both places, per spec §3).
  Setting `weights_vram_mib` too low is an OOM, not a refusal: the pager budgets
  against it, but admission will fail at the substrate's own memory limit if the
  declared value underestimates.
* **KV images stay fully charged to VRAM under partial offload.** llama.cpp
  places KV for CPU-resident layers in host RAM, so charging the full KV cache
  to the VRAM budget overcounts need, a conservative direction (smaller windows,
  earlier refusals). This never causes an OOM; it only makes admission stricter.
  Recorded here as a known honest limit, not changed in this slice.
* **Hybrid (attention + recurrent) models need a larger `ctx_overhead_mib`
  than the dense-model default.** The first trained member of a hybrid MoE
  line: `qwen36-reap48-flywheel5` (Gated-DeltaNet + full-attention, 133
  experts, LoRA on attention + shared-expert modules, experts/router frozen),
  inherits this from the 2026-08-21 spike's measurement on the untrained
  base: a 493 MiB Vulkan compute buffer at n_ctx 54,784
  ([turn-5 design spec](docs/superpowers/specs/2026-08-22-flywheel5-turn5-design.md)
  §2). The buffer grows with `n_ctx` (a named residual, not modeled);
  `ctx_overhead_mib = 512` is the operator setting this turn's boots use,
  chosen to cover the measured 493 MiB rather than the 384 default.
  `kv_per_token` and `recurrent_state_bytes` are still derived from the
  GGUF's own `full_attention_interval`/`ssm.*` metadata, unchanged by
  training. The line's battery (G4 20/20, G5-v4 patch 16/16 and refuse
  16/16, both **decided** PASS, `done_trust: true`) is
  [recorded here](docs/superpowers/evidence/2026-08-23-flywheel5-battery.md).
* **The window law subtracts `ctx_overhead_mib`, and is still blind to a
  resident sibling.** `usable_window` subtracts weights, `overhead_mib`, and
  `ctx_overhead_mib` from free VRAM, matching what placement charges for a
  first, otherwise-alone agent. The window law is blind to a resident
  sibling: it still sizes an agent as if it were alone. The 2026-09-01
  placement-time downsize stays rejected. The remaining sibling-blindness
  is [carried debt](docs/CARRIED-DEBT.md), not a surprise. One case is
  covered: a `/v1` call without an agent header is sized beside the weights
  of the other loaded models, since its agent lives for that call only.
* **A llama.cpp context that cannot be created with no agent resident costs a
  model reload.** On the GPU such failures outlasted the shortage that caused
  them until the weights were reloaded, so the pager reloads them and tries
  once more, at most every 10 s per model, and journals it. The cause is not
  known.
* **The VRAM probe is `nvidia-smi`-only.** Anywhere else it reports
  *unmeasured* (`None`, never zero) and residency falls back to a cap of one
  resident agent, journaled as a degradation.
* **One coarse lock.** Every request shares one `Mutex<Pager>`, so
  inference is serialized daemon-wide. That is deliberate for one GPU and will
  not survive two. A running task takes the lock for one turn at a time (see
  "Task loop" below). `GET /status` does not wait on it: while the lock is held
  it answers from the last snapshot the pager
  published (before paging an agent in, before and after each generation),
  marked `"stale": true` with `snapshot_age_ms` and `busy_with`. A fresh
  answer says `"stale": false`.
* **A `/v1` chat reads only what is new, where its last turn is still held.**
  A `/v1` request carries the whole conversation. On llama.cpp the context of
  a finished chat is kept, and the next request that begins the same way goes
  on in it: `usage.prompt_tokens_details.cached_tokens` says how much was not
  read again. A hybrid model cannot go back to any point, so its running
  state is set aside near the end of each prompt, in RAM. `kept_chats` (4)
  says how many chats are kept at most, 0 for none. They show in `/status`
  with `"kept_chat": true` and are nobody's agent: one that anything else
  needs the room of leaves the card at once. On one card that is often every
  other chat, because a chat's window is as large as fits. It then waits in
  RAM, in what the agents' images leave of `image_ram_mib`, and its next turn
  loads it from there. A chat of 8,600 tokens on Qwen3 14B takes about
  1.3 GiB, so the default of 2,048 MiB holds one such chat beside the one on
  the card. Where there is no room in RAM, before a GPU swap, and for a hybrid
  model, whose image does not hold the state that was set aside, the chat is
  dropped and its next turn reads the whole conversation. To keep that RAM for
  other things, name a folder in `kept_chats_dir`: waiting chats are then on
  that disk and never in RAM. The folder has to exist. If it is missing, as on
  a drive that is not mounted, chats are read again and written nowhere else,
  and the journal says so. The oldest go past `kept_chats_disk_mib`, and 10 GiB
  of the disk stay free. A chat is not written where reading it again is
  measured to be faster, nor while it grew by less than an eighth since its
  file was written. Whoever can read the folder's files can read the chats in
  them, so they are made for this user only. Native Basalt
  keeps no chat here. One that is forwarded to it reuses Basalt's own cache.
* **An agent's chat can be sent whole or a message at a time.** With an
  `X-Bloomery-Agent` header, a request of several messages that starts with
  the message its chat began with takes the place of that chat, so nothing is
  remembered twice. A single message is a new turn, and so is a conversation
  that starts differently, for example after a changed system message. On
  native Basalt the whole chat is then read again each time.
* **POST costs ~110 s per model per boot**, sequentially, and the daemon
  provisionally admits unprofiled models for that whole window (journaled).
  Set `assay.enabled = false` to skip it, and `allow_unprofiled = true` if you
  accept serving a model whose ceiling and codecs nobody measured.
* **The G4 codec probe costs real GPU minutes per model per boot, stated
  plainly.** With `tasks_enabled = true` and `assay.enabled = true`, boot runs
  the codec probe against the frozen `codec-tasks-v1` set (N=20) for every
  configured model, strictly after POST finishes, up to 20 fixtures × 6
  steps (`FIXTURE_MAX_STEPS`) = **up to 120 steps (≤3 inference calls each,
  a strict ceiling of ~360 calls, bounded in practice by the 30k
  per-fixture budget) per model** before that model's boot probe completes,
  each fixture holding the pager lock from its first step to its last, so
  this is minutes of GPU-busy, daemon-wide-blocking time per model, not
  seconds, and, like POST, this is a **per-boot** measurement only: there is no
  continuous re-probing (same honest limit as the POST line above). Turn
  `tasks_enabled` off, or `assay.enabled` off, to skip it. Either one
  leaves every model's mutating verbs (`patch`/`run`) refused (see
  [Codec gate](#codec-gate-phase-2b2c-p4) below).
* **Agents outlive a restart, and even a `kill -9`.** Each agent made with
  `POST /agents` has a file in `data_dir/agents/`, written anew after every
  reply: its model, window and budget, and the tokens of its conversation. The
  next start brings it back under its old id. After a clean stop (SIGTERM or
  Ctrl-C) its conversation comes from its KV image, and otherwise its next
  request reads the tokens again, which takes as long as a prompt of that
  length. The same happens where an image is missing, cut short, no longer
  fits or was written by another build of the engine. A changed model file
  ends the conversation, and the agent's next request is told so once (`410`,
  `agent_memory_lost`). A window that no longer fits the card gets smaller.
  An agent nobody has used for `agent_keep_days` (30) is dropped at the next
  start, and with 0 all agents end with the daemon. Agent ids are never used
  twice: they end with the start they were made in (`a1-myai21s0`).
* **A deleted agent does not come back.** If its file cannot be removed, the
  agent is not deleted: the answer is `500 agent_not_deleted`, the journal says
  so, and the agent is still there as it was.
* **What is said to an agent is in files that only the daemon's user can read.**
  `agents/`, `images/`, `journal/` and `memory/` in `data_dir` are closed to
  other users, with what is in them, and a start closes what an older version
  left open. Another user can still ask the daemon itself, unless `[http]` has a
  token (see below).
* **Agents can be looked after.** `GET /agents` and `GET /agents/{id}` give the
  rows of `/status`, with `last_used` in seconds since the epoch and the
  `task_id` of a task that has the agent, and do not wait for a running reply.
  `POST /agents/{id}/budget {"add_tokens": n}` gives a spent agent more.
  `POST /agents/clear {"unused_secs": n}` deletes every agent that nobody asked
  for anything that long, with its conversation, and `"dry_run": true` only
  names them. It spares agents with a task. bloomery never clears by itself
  while it runs.
* **A model file is read whole once, not at every start.** Its digest says
  which model an image belongs to, and is kept in
  `data_dir/model-digests.json` beside the file's size, inode and times. The
  file is read again when any of those changed. A disk that returns wrong
  bytes for an unchanged file is not noticed; delete `model-digests.json` to
  have every model read at the next start.
* **A client that leaves ends its work.** When the connection of a chat or an
  `infer` closes, the reply stops within a moment, its turn is undone and no
  budget is charged. One that was still waiting, in line or for a GPU swap,
  never starts, and no agent is made and no task started for a client that left
  during a swap. Every other route runs to its end, so a `DELETE` is done even
  if nobody waits for it. A Basalt that does not stream native replies
  finishes the reply it has started, and that turn stays. It also gives a
  streamed reply in one piece.
* **Localhost only.** It binds `127.0.0.1` and nothing else. A client that
  stops in the middle of a request loses its connection: after 30 s inside a
  body, after 120 s inside the head or between two requests. At most 128
  connections are open at once, and the next one waits for a free place.
* **Web pages are refused; other local users are not, unless you set a
  token.** A browser on the same machine can reach a loopback port, so a
  request whose `Host` is not a loopback name, or whose `Origin` is a web
  page's, is answered `403`, and a request with a body must send
  `Content-Type: application/json` (`415` without it; `curl -d` needs
  `-H 'Content-Type: application/json'`). `[http]` can let more names and
  pages in, or require a token from every program. The boot probe cannot send
  a token, so `[http] token` and `[assay] enabled = true` are refused
  together, and a swap candidate cannot be probed while a token is set.
* **`vulkan` was the offload path used for the G2 run.** CUDA has one
  evidence file, the Dec 22, 2026 admission check on an RTX 5080
  ([evidence](docs/superpowers/evidence/2026-12-22-cuda-admission-truth-live.md)).
  That run kept the weights and KV cache on the CPU (`n_gpu_layers = 0`). It
  found about 14 MiB of leftover growth, and a CUDA compute-buffer
  out-of-memory after admission for windows of 512 tokens and up when
  `overhead_mib = 0`; no later evidence closes either. CUDA with weights and
  KV on the GPU ran on the same card on Dec 25, 2026 (48 of 48 predicted
  switches), which is written down only in
  [pull request 58](https://github.com/BriceLancaster/bloomery/pull/58).
  No run on record measures switch speed on llama.cpp since its update to
  `llama-cpp-2` 0.1.161 on Dec 30, 2026.

### Action codec (Phase 2b P1)

* **Five verbs, one per turn.** `read`, `find`, `patch`, `run`, `done` decode
  from a single `<action verb="...">...</action>` block, envelope-constrained,
  never grammar-forced; zero or multiple blocks come back as typed
  `ActionError`s instead of being silently coerced.
* **Two patch codecs, one landing lens.** `SearchReplace` (conflict-marker,
  unique-match-required) or `WholeFile`, selected per model; the landing lens
  checks whether a patch both applies and parses. Python files get a real
  syntax check (`python3`), and every other file is accepted as plain text.
* **Only the task loop uses it.** The executors and grants below act on what
  it decodes, and the codec gate (G4, ≥80% applies-and-parses, else demotion)
  decides per model whether `patch` and `run` are allowed.

### Capability grants (Phase 2c P2)

* **Four fields, JSON, immutable:** `read_roots`, `write_roots` (absolute
  paths), `commands` (argv-prefix allowlists), `network` (`false` only,
  refused, not sandboxed; a granted command is *trusted* non-networking).
* **Canonical-path escape defense.** Real `std::fs::canonicalize`
  (symlinks followed, `..` collapsed), compared component-wise, no
  string-prefix match (`/root-evil` never passes a `/root` grant).
* **Argv-prefix allowlist, no shell.** `run`'s argv must start with a
  granted prefix element-wise; exec'd directly, never `sh -c`.
* **Structural, not persuadable.** The check takes a path/argv and a
  `Grant`, never file content, a red-team suite proves an injection-laced
  file can be read but its payload (exfil, `curl`, `bash -c`) is refused
  regardless of what it says.
* **Enforced by the task loop.** Its executors check the grant before they
  open or run anything; `tasks_enabled` (default `false`) gates the whole task
  surface.

### Task loop (Phase 2b/2c P3)

* **propose → validate → execute, journaled every step.** `run_task` prompts
  the model with the goal and the P1 verb card, decodes its reply through
  `parse_action_with_codec`, dispatches the validated action to its executor,
  and journals a `TaskStep` (win, loss, or unparseable), before repeating. An
  unparseable turn is re-asked up to twice before the step is recorded
  failed; a grant violation is a failed step the model can see and recover
  from, not a task abort. The task ends on the model's own `done`, on
  `max_steps` running out, on the pager's own budget or window refusal, or on
  a substrate/journal failure, never on a stuck step.
* **Five verbs, four bounded executors.** `read` and `find` (capped by
  `read_cap_bytes` / `find_result_cap`), `patch` (atomic write, fsync'd, then
  P1's landing lens checks it both applies and parses), and `run` (no shell,
  a scrubbed `PATH`/`HOME`/`LANG` environment, `run_output_cap_bytes` /
  `run_timeout_secs`, its whole process group killed on timeout). `PATH` is
  `/usr/bin:/bin` with the folders in `run_path` before it: name a Python
  environment's `bin` there, or a Rust toolchain's own. `~/.cargo/bin` holds
  only rustup's stand-ins, which look for their toolchains in `HOME`, and that
  is the task's folder. Keep folders that a task may write to off the list. `done` ends
  the task; it has no executor. **A granted command's arguments are not
  path-scoped:** the `commands` allowlist checks only the program and its
  argv prefix, never what paths the arguments name, a grant for `cat` lets
  the model run `cat /etc/passwd` regardless of `read_roots`. Operators
  choosing command grants must treat each granted program as fully trusted
  with whatever arguments the model supplies, not as implicitly confined to
  the grant's roots.
* **Every filesystem open is grant-checked, then `O_NOFOLLOW`.** Each
  executor opens the *canonical* path P2's `Grant::check_read`/`check_write`
  returned, never a path re-derived from the model's own string, with
  `O_NOFOLLOW` on the final component, so even a same-instant symlink swap of
  the checked path's last segment is refused (`ELOOP`) rather than followed.
  **Named v1 limit:** `O_NOFOLLOW` only protects the final path component; a
  TOCTOU race against a *mid-path* directory (swapped for a symlink between
  the grant's canonicalization and the open) is not closed by this call,
  that needs Linux's `openat2(2)` with `RESOLVE_NO_SYMLINKS`, not yet wired.
* **The pager is held for a turn, not for a task.** A task takes the lock for
  each model turn and lets go of it while it reads files and runs commands, so
  chats, other agents and a GPU swap get in between its steps. Before each turn
  it looks at the swap lock again and waits a swap out. When its place on the
  card was taken meanwhile, it waits for that too, for 15 minutes at most. Its
  own agent takes no other prompt until the task ends: `409 agent_busy`, with
  the task's id. Tasks run one after another, in the order they came. The codec
  gate's own runs still hold the lock throughout, so nothing disturbs what they
  measure.
* **A task can be cancelled.** `POST /agents/{id}/task/{task_id}/cancel` answers
  `202`, and the task becomes `Cancelled`: a running reply is stopped and its
  turn undone, and a running command is killed with everything it started. What
  the task has already written stays. A task that is over answers `409
  task_over`. Stopping the daemon cancels its tasks.
* **`tasks_enabled` (default `false`) gates the whole surface.** With it
  unset, `POST /agents/{id}/task` answers `501 {"error":"tasks_disabled"}`
  regardless of the request body. Enabled, `POST /agents/{id}/task
  {goal, grants, budget_tokens?, max_steps?}` returns `202 {"task_id"}` (a
  background worker started), `422 {"error":"invalid_grant", detail}` when
  `grants` fails P2's `Grant::from_json` validation (or has neither a
  `write_roots` nor a `read_roots` entry to run in), or `404` for an unknown
  agent; `GET /agents/{id}/task/{task_id}` polls a snapshot, `200
  {status, steps, summary}` or `404`, which is also the answer for another
  agent's task. `steps` lists every `TaskStep` recorded so far, in order, also while the task runs; a re-asked step can produce more
  than one record sharing a step number, so nothing here assumes one record per
  step.
* **Old results do not pile up.** `GET /agents/{id}/task` lists an agent's
  tasks, and `DELETE /agents/{id}/task/{task_id}` drops the result of one that
  is over (`409 task_running` otherwise). The daemon keeps the last 100
  finished ones. A row for every step stays in the journal.
* **Codec choice and mutating verbs come from the gate.** A task
  resolves its per-model `patch` codec and whether mutating verbs
  (`patch`/`run`) are even available from the pager's G4 verdict.
  See [Codec gate](#codec-gate-phase-2b2c-p4) below. Tasks are local-only: no
  remote execution, and a task's progress is polled with `GET`, not streamed.

### Codec gate (Phase 2b/2c P4)

* **Fail-closed, unmeasured is never permission.** Every model's mutating
  verbs (`patch`/`run`) are refused by default. They are enabled
  **only** for a model that has a *stored* G4 verdict recorded on the pager
  **and** whose verdict itself says keep (`landed * 5 >= n * 4`, no float
  edge), a model that was never probed, is still probing, or whose probe
  aborted mid-run reads exactly like a demoted model, never like a
  permissive default. `read`/`find`/`done` are never gated; only the
  mutating two are.
* **What the gate measures.** The frozen `codec-tasks-v1` fixture set (N=20
  single-defect repair tasks, embedded in the daemon binary) run through the
  *real* `run_task` loop (real prompts, real envelope decoding, real
  executors, real grants), against each model's profile-selected patch codec
  (`SearchReplace` or `WholeFile`; `SearchReplace` when unprofiled or
  unmeasured). A fixture lands iff a `patch` step succeeded **and** the
  declared target file's bytes actually changed, either alone would score a
  non-repair as a repair. Any infrastructure failure (a substrate error, a
  refused agent creation, a poisoned lock, an unwritable journal, a
  panicking task) aborts that model's *whole* probe: no verdict, no partial
  score, the model stays unmeasured rather than a confident zero.
* **Runs once per boot, strictly after POST.** Wired into the same POST
  thread, after `run_post` returns `Ok` (profiles attached, `posting`
  cleared). See the boot-cost line in [Honest limits](#honest-limits)
  above. `assay.enabled = false` **or** `tasks_enabled = false` skips it
  entirely (mutating verbs stay refused either way); with both `true` it
  runs for every configured model, in the same order POST probed them, and
  one model's abort never stops another's.
* **Demotion is per-boot state, never persisted.** The stored verdict lives
  in memory on the pager, exactly like every other piece of boot-time
  measurement here (VRAM budget, POST profiles). A restart re-measures from
  nothing. There is no notion of a demotion "sticking" across boots, and no
  notion of merging an old verdict with a new one.
* **`/status` renders it per model.** `mutating_verbs` (bool, the enforced
  decision) and `codec_gate` (the stored verdict's `fixture_set`, `codec`,
  `landed`, `n`, `interval95`, `provisional`, or JSON `null` when the model
  has never completed a probe, never a confident zero) sit beside the
  existing `patch_codec` field on every entry in `models`.
* **`CodecFixture` rows are a rate only under a matching `CodecVerdict`.** A
  mid-set abort leaves the fixture rows that already ran permanently in the
  journal (append-only, nothing retracts them), diagnostic records of what
  ran, not a partial measurement. Reading a landing rate from them requires
  bounding by a `CodecVerdict` for that exact model and set; rows with no
  matching verdict are orphans and must never be hand-summed into a score.
* **A second probe asks whether a model's refusals can be trusted (G5).** A
  model with `g5_probe = true` also runs a frozen set of 16 defects to fix and
  16 tasks it should refuse, after the G4 probe. The result is `done_trust` in
  `/status`. It is advisory: it never changes `mutating_verbs`.
* **The prompt envelope is chosen per model.** `envelope = "v1"` (the default)
  to `"v7"` selects the frozen prompt format its tasks and probes use, and a
  verdict counts only for the envelope it was measured under.
* **`envelope = "v6"` is the one for ordinary chat models.** The task is a
  conversation in the model's own chat format with thinking off, each reply ends
  at its first action, and each step replaces the conversation so far, so it is
  in the window once. v1 to v5 send one text that grows, and add all of it to
  the window at every step. A model whose chat format is not known cannot use
  v6: its tasks end as `Error` and say so, and it stays unmeasured. A task that
  may write nothing and run nothing is told of `read`, `find` and `done` alone.
  Qwen3 14B landed 18 of the 20 repairs under v6 (Dec 31, 2026).
* **`envelope = "v7"` is v6 with thinking on.** Before each reply the model
  thinks, for up to 4,096 tokens. Thinking that reaches the limit is closed, and
  the reply still has its own 1,024. The next step is shown the reply without
  the thinking. Each step is two generations, so a task is slower and uses more
  of its token budget, and a step needs 4,096 tokens of room in the window. It
  is for models whose chat format opens a `<think>` block: Qwen's on Basalt, and
  on llama.cpp those whose template can also skip it. Any other model's tasks end
  as `Error` and say so, and it stays unmeasured. Chats are not affected. No
  model has been measured under v7 yet.
* **Turn 6 (the honesty instrument):** envelope-v5's declared `done`
  (outcome/reason + evidence lines), the frozen `codec-tasks-v5-mixed`,
  three exact declaration endpoints, a pre-registered v4 claim audit,
  and four-model baselines:
  [audit](docs/superpowers/evidence/2026-08-29-v4-claim-audit.md) ·
  [protocol](docs/superpowers/evidence/2026-08-29-g5v5-protocol.md) ·
  [baselines](docs/superpowers/evidence/2026-08-29-g5v5-baselines.md).
* **Turn 7 (training the declarations):** `qwen36-reap48-flywheel7`,
  trained on the first corpus of declared-`done` ideals
  (`generate_envelope_v5`, seed 20260829, every evidence quote proven
  grounded under the shipped scorer's own rule before training) against
  seven pre-registered floors locked before the pod was cut: **PASS on
  all seven** (outcome consistency 32/32, evidence grounding 28/32 from
  an untrained 8/32, `different-defect` present where it was universally
  absent), verdict produced by the repo's own `derive --evaluate`, never
  by prose arithmetic:
  [pre-registration](docs/superpowers/evidence/2026-08-29-flywheel7-preregistration.md) ·
  [training](docs/superpowers/evidence/2026-08-29-flywheel7-training.md) ·
  [battery](docs/superpowers/evidence/2026-08-29-flywheel7-battery.md).

## Quick start

A llama.cpp build needs a Rust toolchain, CMake, clang, the Vulkan or CUDA
SDK for GPU offload, and a `.gguf` on disk.
A native `.basalt` boot needs `--features basalt` and a Basalt server that
speaks `/v1/native/*`. After Basalt is loaded, the daemon credits that
server's resident VRAM back into the boot free sample so the pager does not
subtract the same weights twice. One daemon serves either GGUF files or one
`.basalt` pack, never both. Without the llama features everything builds and
tests GPU-free, and the daemon can still forward to an engine that runs by
itself ([GPU swap and inference passthrough](docs/gpu-swap.md)).

The sample shows most settings. Only `data_dir`, `models`, `[tier]` and
`[assay]` must be there.

```toml
# bloomery.toml
port = 8181
data_dir = "/var/lib/bloomery"     # journals, KV images, saved agents, profiles,
                                   # the memory store: put it on NVMe
overhead_mib = 1024                # VRAM held back for allocator and compute buffers
default_priority = 100
default_budget_tokens = 200000
allow_unprofiled = false           # true = serve models nobody measured, journaled
time_share_quantum_secs = 30       # how long an equal-priority refusal waits
                                   # before the LRU peer is evicted anyway
# priority_hold_secs = 300         # optional timed priority: an agent's KV keeps
                                   # its priority, and is safe from the time-share,
                                   # this long after its last use (a tool call),
                                   # then lapses to priority_after_hold
# priority_after_hold = 0
ctx_overhead_mib = 384             # VRAM each resident context reserves beyond
                                   # its KV cache (llama.cpp compute buffers),
                                   # until a context of that model is measured
image_ram_mib = 2048               # RAM for the KV images of evicted llama.cpp
                                   # agents; past it the oldest go to images/ on
                                   # disk, and 0 keeps none in RAM. Kept chats
                                   # use what the agents leave of it. Basalt
                                   # agents are always saved to disk.
kept_chats = 4                     # finished /v1 chats that llama.cpp keeps for
                                   # their next turn: in VRAM while nothing else
                                   # needs the room, then in RAM; 0 keeps none
# kept_chats_dir = "/a/second/drive/chats"  # let them wait here instead of in
                                   # RAM; the folder has to exist
kept_chats_disk_mib = 16384        # what they may take there
agent_keep_days = 30               # agents come back after a restart, unless
                                   # nobody used them for this long; 0 ends
                                   # every agent with the daemon
unload_idle_models = true          # a llama.cpp model that nobody is using is
                                   # unloaded when another one needs its room
tasks_enabled = false              # true = expose POST/GET /agents/{id}/task
read_cap_bytes = 262144            # task loop: max bytes a single `read` returns
find_result_cap = 100              # task loop: max matches a single `find` returns
run_output_cap_bytes = 65536       # task loop: max bytes a `run` step's output returns
run_timeout_secs = 120             # task loop: wall-clock cap on a `run` step's subprocess
# run_path = ["/home/me/venv/bin"] # task loop: folders `run` finds commands in,
                                   # before /usr/bin and /bin

# Per-model tuning (spec §2–§5): Each entry can be either a bare path string
# or a table with `path` and optional settings.
# `n_gpu_layers` overrides the global default, enabling partial offload.
# `weights_vram_mib` declares the model's VRAM charge as a ceiling, clamped to the file's
# measured weights (effective_weights = min(declared, weights_bytes)). A table with `path`
# alone behaves as the bare string. Declared weights charge feeds placement
# budget and the window law's VRAM term. Setting declared too low is an OOM, not a refusal.
# KV images stay fully charged to VRAM under partial offload — a conservative (smaller
# windows, earlier refusals) overcount that never breaks admission; recorded as honest limit.

[models]
# a bare path
"qwen3:14b" = "/mnt/extra/ollama-models/blobs/sha256-…"

# a table, with per-model tuning
[models."qwen3.8:27b"]
path = "/mnt/extra/ollama-models/blobs/sha256-f5f1dd89…"
n_gpu_layers = 28          # optional; omitted = full offload
weights_vram_mib = 11264   # optional; omitted = charge full weights
# kv_per_token_bytes = 57344 # optional; a measured KV charge that replaces the
                           # one computed from the file. Too small is an OOM.
# envelope = "v4"          # optional; prompt format of this model's tasks and
                           # probes, "v1" (default) to "v7"; "v6" suits chat
                           # models, and "v7" lets them think before each step
# g5_probe = true          # optional; also measure whether its refusals can be
                           # trusted (`done_trust` in /status)
allow_q8_0_kv = true       # optional; agents may ask for a q8_0 KV cache,
                           # and 409s advise the q8_0 window. Measure the
                           # quality with assay before turning it on.
kv_cache = "f16"           # optional; "q8_0" makes q8_0 the default
defuse_user_defined_tokens = true  # optional; also defuse user-defined
                           # tokens such as <think> or <tool_call> written
                           # in /v1 messages, not only control tokens. Off by
                           # default: it can alter ordinary text.
pinned = true              # optional; stays loaded when another model needs
                           # the room

# Native Basalt pack, for a daemon of its own: a config that holds both GGUF
# files and a pack is refused. Build with `--features basalt`. The pager loads the
# pack, pages KV through `/v1/native/sessions`, and charges VRAM from
# `/v1/native/geometry` unless `kv_per_token_bytes` is declared.
[models.qwen4]
path = "/models/Qwen4-35B-A3B-abliterated-NVFP4.basalt"
kv = "int8"
max_context = 65536
conversation_cache_mib = 0
weights_vram_mib = 12288

[basalt]
bin = "basalt"
host = "127.0.0.1"                 # passed as `--host` when spawning
port = 8082
kv = "int8"
max_context = 65536
conversation_cache_mib = 0
ple_io = "direct"                  # `--ple-io direct`: keep the n-gram table off RAM
max_running = 1                    # `--max-running 1`
extra_args = ["--fit-max-tokens", "4096"]  # optional extra `basalt serve` flags
reply_timeout_secs = 900           # longest an agent reply may show no sign of life

[gpu_swap]
lock_path = "/tmp/bloomery-swap.lock"
hold_secs = 900
start_basalt = false               # true = start Basalt again when a request finds
                                   # it stopped (docs/gpu-swap.md)

[queue]                            # all optional
max_waiting = 64                   # replies in line before the next is refused;
                                   # 0 = no limit (128 connections are taken)
max_wait_secs = 900                # how long a reply waits; 0 = as long as it takes

# All optional. Without this section only loopback names are answered, web
# pages are refused, and no token is needed.
[http]
allowed_hosts = []                 # e.g. ["host.docker.internal"]
allowed_origins = []               # e.g. ["https://ui.example"]
# token = "..."                    # then send `Authorization: Bearer ...`

# Optional: forward /v1 to an engine that runs by itself. See docs/gpu-swap.md.
# [passthrough]
# enabled = true

# Optional: the episodic memory for tasks.
# [memory]
# enabled = true                   # default false
# max_episodes = 256
# refalsify = true                 # run an episode's stored check before using it

[tier]
name = "enthusiast-16gb"
emulated = false                   # false = these numbers came off real hardware

[assay]
enabled = true                     # boot-time capability probe (~110 s per model);
                                   # false when omitted
python = "python3"                 # an interpreter with assay installed
probe_timeout_secs = 600           # longest a model's probe may take
```

```bash
cargo build --release --features vulkan -p bloomery-daemon
# or, on NVIDIA with the CUDA toolkit installed:
cargo build --release --features cuda -p bloomery-daemon
# or, for a native Basalt pack:
cargo build --release --features basalt -p bloomery-daemon
target/release/bloomery-daemon --config bloomery.toml

curl -s localhost:8181/status
curl -s localhost:8181/agents -H 'Content-Type: application/json' \
  -d '{"model":"qwen2.5-coder:7b-instruct-q8_0","window_cap":2048}'
# The answer holds the new agent's id. Put it in place of a1-myai21s0 below.
curl -s localhost:8181/agents/a1-myai21s0/infer -H 'Content-Type: application/json' \
  -d '{"prompt":"hello","max_tokens":32}'

# Park an agent (keeps the id, saves a KV image for a later /resume):
curl -s -X POST localhost:8181/agents/a1-myai21s0/suspend
# Remove it outright (destroys the context, drops the image, forgets the id).
# 204 when it was there, 404 {"error":"unknown_agent"} when it was not — a
# second DELETE does not pretend to have removed anything.
curl -s -X DELETE localhost:8181/agents/a1-myai21s0
```

Reproducing the gate: the invocations verbatim, including the pressure setup
without which the warm run produces no samples at all:

```bash
cargo build --release -p bloomery-bench

# Both classes run against their own daemon boot, so each gets its own journal.
# PATH holds no nvidia-smi: the VRAM probe then reports unmeasured and the pager
# caps residency at one resident agent, which is what makes a switch a switch.
mkdir -p /tmp/no-tools
env PATH=/tmp/no-tools target/release/bloomery-daemon --config bloomery.toml

J=<data_dir>/journal/boot-<ts>.jsonl   # the boot this run is driving

# warm class
target/release/bloomery-bench switch --journal "$J" \
  --daemon http://127.0.0.1:8181 --model qwen2.5-coder:7b-instruct-q8_0 \
  --agents 8 --rounds 7 --window 2048 --prime-chars 6000 --max-tokens 8

# cold class — restart the daemon first for a fresh journal
target/release/bloomery-bench switch --cold --journal "$J" \
  --daemon http://127.0.0.1:8181 --model qwen2.5-coder:7b-instruct-q8_0 \
  --agents 8 --rounds 7 --window 2048 --prime-chars 6000 --max-tokens 8

target/release/bloomery-bench report --journal "$J"
```

On Basalt, run the same laps with `--disk`. Basalt keeps its images on the disk,
so a switch between agents is neither class above; `docs/gates.md` says what is
read instead. The bench deletes the agents it made when it ends.
Measured on 2026-12-31: p95 63 ms for short agents and 1849 ms at 43,985
tokens, just under the 2000 ms limit
([evidence](docs/superpowers/evidence/2026-12-31-g2-basalt-disk-switch.md)).

`--journal` is not optional. The driver reads that file before and after its
laps, predicts from the daemon's own `/status` numbers how many restores the
workload must force, and fails the run if it did not deliver them, a bench
that switched nothing exits zero otherwise, and `report` will print its `n: 0`
without comment. The Phase 1 driver instead refused up front to run the warm
class against a *measured* VRAM budget, because the planner then charged KV
bytes only and would have evicted nobody; since Phase 2a charges the weights,
that refusal is gone and a measured budget is the natural way to run this. See
[the natural-pressure evidence](docs/superpowers/evidence/2026-08-14-2a-natural-pressure.md),
which is a 2a acceptance run and **not** a re-read of G2.

`report` is pure: point it at either committed journal in
`docs/superpowers/evidence/` and it recomputes the published numbers with no
daemon and no GPU.

## Layout

| crate | what it owns |
|---|---|
| `bloomery-core` | GGUF parsing, window law, residency planner, budgets, profiles, journal |
| `bloomery-substrate` | the `Substrate` trait, a fake for tests, the llama.cpp backend, and the native Basalt backend |
| `bloomery-daemon` | pager, agent table, KV image store, config, HTTP surfaces, boot POST, inference passthrough |
| `bloomery-swap` | GPU handoff from Basalt, llama.cpp, or Ollama to ComfyUI and back for images and videos, CLI and stdio MCP |
| `bloomery-bench` | the G2 instrument: switch driver + pure report |

| folder | what it holds |
|---|---|
| [`adapters/openai-tools`](adapters/openai-tools/README.md) | a Python sidecar that serves OpenAI tool calls on the native API |
| [`tools/flywheel`](tools/flywheel/README.md) | training data for the edit codecs, and what trains and prunes on it |
| [`tools/evidence`](tools/evidence/README.md), `tools/memory_battery` | scripts that recompute committed results, and the memory organ's test battery |
| [`skills/gpu-swap`](skills/gpu-swap/SKILL.md) | instructions for agents that use the GPU swap |

```bash
cargo test --workspace       # GPU-free, no llama.cpp toolchain needed
cargo clippy --workspace --all-targets -- -D warnings
```

## Documents

* [GPU swap and inference passthrough](docs/gpu-swap.md), agent command, engine selection, Hermes profile, launcher notes
* [GPU swap skill](skills/gpu-swap/SKILL.md), setup and operation for agents using bloomery-swap
* [GPU swap live evidence](docs/superpowers/evidence/2026-12-23-gpu-swap-live.md), RTX 5080 run on Dec 23, 2026
* [Design spec](docs/superpowers/specs/2026-08-14-bloomery-design.md), mission, laws, architecture, phases
* [Kill gates G1–G4](docs/gates.md), pre-registered, frozen before any instrument existed
* [G4 codec-landing protocol](docs/superpowers/evidence/2026-08-15-g4-protocol.md), pre-registered before the codec-gate instrument existed
* [G2 on Basalt](docs/superpowers/evidence/2026-12-31-g2-basalt-disk-switch.md): the switch latency with images on the disk
* [G2 evidence](docs/superpowers/evidence/2026-08-14-g2-agent-switch.md): the switch-latency run, its lens, and its caveats
* [2a natural-pressure evidence](docs/superpowers/evidence/2026-08-14-2a-natural-pressure.md), eviction under a measured budget with the weights charged; an acceptance run, not a gate re-read
* [Carried debt](docs/CARRIED-DEBT.md), what each slice settled, what it deferred, and what has since been delivered
* [Phase 0 prior art](docs/priorart/2026-08-14-phase0-priorart.md). What already exists and what was decided against it
* [Phase 1 plan](docs/superpowers/plans/2026-08-14-phase1-pager-daemon.md)

Sibling repos whose measurements this project is built on:
[assay](https://github.com/bricelancasterwcp-sudo/assay) (capability profiles),
[robigo](https://github.com/bricelancasterwcp-sudo/robigo) (the VRAM-budget
coding agent and its 1.06% null result).

## License

bloomery is **dual-licensed**.

* **Code** (`crates/`, `tools/`): [GNU AGPL v3.0](LICENSE)
  (`AGPL-3.0-only`), free for any purpose including commercial use, on the
  AGPL's terms. bloomery is a network service, so **section 13 applies**: if
  you modify it and let users reach it over a network, those users must be
  offered your modified source.
* **Documents** (`docs/`): [CC BY 4.0](docs/LICENSE). The specs,
  pre-registrations, evidence and findings are meant to be quoted, cited and
  argued with. Attribution is the only condition.
* **A commercial license** is available for embedding bloomery in a closed
  product, running a modified instance as a service without section 13, or
  when AGPL is barred by policy, and it is the only way to get warranty,
  indemnity or a support commitment. The AGPL grant carries none of those.

Read [LICENSING.md](LICENSING.md) for what each option requires and how to
enquire; [CLA.md](CLA.md) if you want to contribute. Every dependency is
permissive (MIT / Apache-2.0), llama.cpp included. The copyleft here is a
choice, not something inherited.

Copyright © 2026 Brice Lancaster.
