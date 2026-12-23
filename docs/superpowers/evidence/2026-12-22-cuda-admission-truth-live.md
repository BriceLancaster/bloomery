# CUDA admission truth: live run on the RTX 5080 at 7dcd85d (2026-12-22)

Branch `cursor/cuda-admission-truth-85d3` at `7dcd85d` ("fix: move nvidia-smi runner into live VRAM closures"), built in the worktree `/tmp/bloomery-pr37`. The daemon was built with a local, uncommitted `cuda` feature that forwards to `llama-cpp-2/cuda` (CUDA 13.1), so the backend was CUDA. Both boots logged `ggml_cuda_init: found 1 CUDA devices ... NVIDIA GeForce RTX 5080, compute capability 12.0`. The model was `qwen2.5-1.5b-vtt-q4.gguf` with `n_gpu_layers = 0`, so the weights and KV cache stayed on the CPU (`offloaded 0/29 layers to GPU`). The CUDA backend still reserves its compute buffer on the GPU. `weights_vram_mib = 0`, POST disabled, `allow_unprofiled = true`, port 8181. Basalt (pid 2833606, 12294 MiB) stayed resident and was not touched.

## Boot D, 23:43:10 CST, low overhead (`overhead_mib = 0`, `ctx_overhead_mib = 64`)

Driver before boot (23:43:04 CST): `15026 MiB used, 814 MiB free, 16303 MiB total`.
Driver after boot (23:43:10 CST): `15034 MiB used, 806 MiB free`. bloomery was not in the GPU process list at boot.
Budget in the refusal lines: 853540864 B = 814 MiB.

### Check 1: a small admission that fits is admitted

Agent a1, `window_cap` 64. Driver before resume: `15034 MiB used, 806 MiB free`. `POST /agents/a1/resume` returned HTTP 204. After resume bloomery held 482 MiB (CUDA context plus a 220.04 MiB CUDA0 compute buffer), driver `15498 MiB used, 343 MiB free`.

```
{"event":"AgentCreated","id":"a1","model":"qwen2.5-1.5b","priority":100,"window_tokens":64,"bound_by":"user_cap","budget_granted":200000,"epoch_ms":1798004594695}
{"event":"SchedulerDecision","id":"a1","decision":"fits","evicted":[],"epoch_ms":1798004594760}
{"event":"ModelLoaded","model":"qwen2.5-1.5b","duration_ms":226,"epoch_ms":1798004594986}
```

### Check 2: bloomery's own CUDA context is no longer counted as growth

a1 was suspended, which left bloomery holding 260 MiB (driver `15300 MiB used, 541 MiB free`). Agent a2 was created with `window_cap` 32768 and got `window_tokens: 27428`, `bound_by: vram`. `POST /agents/a2/resume` returned HTTP 409.

```
{"event":"SchedulerDecision","id":"a2","decision":"refuse","evicted":[],"epoch_ms":1798004597119}
{"event":"Refusal","id":"a2","needed_tokens":27428,"window_tokens":27428,"detail":"external vram: needed 853524480 B, growth 14680064 B, charged 0 B vs budget 853540864 B","epoch_ms":1798004597119}
```

Growth was 14680064 B = 14 MiB, not the 260 MiB that bloomery held, so bloomery's own CUDA context is excluded. At `c5e3b7b` the same situation journaled growth 276824064 B = 264 MiB.

The 14 MiB is left over. a2's demand, 853524480 B, is only 16384 B under the 814 MiB budget, so this leftover refuses it. The leftover is not bloomery's process memory: bloomery is listed as a compute process with the same 260 MiB in both `nvidia-smi` process tables. It most likely comes from driver-level or graphics memory that moved after boot, but this run did not isolate the source.

### Check 3: an outside allocation after boot is counted and can refuse

Baseline, before the allocation: a4 (`window_cap` 16000) got `SchedulerDecision fits`, and a2 was refused with growth 14680064 B.

A CUDA process started for this run allocated 16 MiB and held 276 MiB including its own CUDA context, from about 23:43:44 to 23:44:15 CST. Driver while held: `15557 MiB used, 283 MiB free`, later `15597 MiB used, 243 MiB free`. Free never went below 243 MiB.

```
{"event":"SchedulerDecision","id":"a4","decision":"fits","evicted":[],"epoch_ms":1798004627390}
{"event":"Refusal","id":"a2","needed_tokens":27428,"window_tokens":27428,"detail":"external vram: needed 853524480 B, growth 284164096 B, charged 0 B vs budget 853540864 B","epoch_ms":1798004627506}
{"event":"SchedulerDecision","id":"a5","decision":"refuse","evicted":[],"epoch_ms":1798004634587}
{"event":"Refusal","id":"a5","needed_tokens":23000,"window_tokens":23000,"detail":"external vram: needed 726564864 B, growth 326107136 B, charged 0 B vs budget 853540864 B","epoch_ms":1798004634587}
```

Growth rose from 14 MiB to 284164096 B (271 MiB) and then 326107136 B (311 MiB). a5 (`window_cap` 23000, needed 726564864 B = 693 MiB) was refused while the allocation was held.

After release (23:44:20 CST): driver `15300 MiB used, 541 MiB free`, and the allocation process was gone.

```
{"event":"SchedulerDecision","id":"a5","decision":"fits","evicted":[],"epoch_ms":1798004660642}
{"event":"Refusal","id":"a2","needed_tokens":27428,"window_tokens":27428,"detail":"external vram: needed 853524480 B, growth 14680064 B, charged 0 B vs budget 853540864 B","epoch_ms":1798004660790}
```

a5 fit again after release, and growth returned to 14 MiB.

### The 512-token window with low overhead

Agent a3, `window_cap` 512: `SchedulerDecision fits`, then `POST /agents/a3/resume` returned HTTP 500 `substrate_error`. llama.cpp logged `allocating 496.09 MiB on device 0: cudaMalloc failed: out of memory` for the CUDA0 compute buffer, with 549 MiB free on the driver. a4 (16000 tokens) and a5 (23000 tokens) also passed admission and then failed the same way. Only small windows (64 tokens here) complete placement while Basalt holds the card.

## Boot E, 23:44:41 CST, repo defaults (`overhead_mib = 1024`, `ctx_overhead_mib = 384`)

Driver before boot: `15010 MiB used, 830 MiB free`. After boot: `15034 MiB used, 806 MiB free`.

Agents created with `window_cap` 512 and 64 both got `window_tokens: 0`, `bound_by: vram`. Both resumes returned HTTP 409 `{"error":"refused","free":0,"max_placeable_tokens":0,"needed":402653184,"reclaimable":0}`.

```
{"event":"Refusal","id":"a1","needed_tokens":0,"window_tokens":0,"detail":"residency: weights 0 B (declared weights_vram_mib; file 986048768 B) + reserved 402653184 B (kv 0 B + ctx overhead 402653184 B) vs budget 870318080 B − overhead 1073741824 B − loaded 0 B − resident 0 B (needed 402653184 B, free 0 B, reclaimable 0 B, largest placeable window 0 tokens)","epoch_ms":1798004689820}
```

The default 1024 MiB overhead is larger than the 830 MiB boot budget, so the residency planner refuses every agent before the model is loaded. bloomery never took GPU memory in this boot, and the CUDA compute-buffer allocation was never attempted. The 512-token compute-buffer OOM therefore cannot be reproduced with the default overhead on this card while Basalt is resident. It still happens with the low-overhead setup.

## Verdict

The admission attribution is correct: bloomery's own post-boot CUDA memory is excluded from growth, an outside allocation after boot is counted and released cleanly, and a small fitting admission is admitted with Basalt resident at boot. Two separate findings remain: a leftover growth of about 14 MiB that refuses a window sized to the full budget, and the CUDA compute-buffer OOM after admission for windows of 512 tokens and up in the low-overhead setup.

## Cleanup

Both daemons and the allocation process were stopped. Basalt (pid 2833606) was still running. The local `cuda` feature edits were reverted before this note was committed.
