# Sound of a longer video: steps for the PC

For the Claude Code session on Brice's PC. **This test needs Brice's own yes.** It isn't a yes to
going live, merging or installing anything.

## Card version

TEST ONLY: which setting makes the sound of a longer video follow its prompt. Nothing goes live.
No merge, push, install, download or custom node; the live swap.toml, workflows folder, daemon and Basalt stay.
Files: bloomery branch video/extend-sound-test, folder sound-test: README.md (these steps), make.py, measure.py.
Use the bloomery-swap already built from f70793d; the swap's code hasn't changed.
1. `python3 sound-test/make.py` writes 18 workflows: now, pin1, pin05, guided, both, colors, each with seeds 101, 202, 303.
2. For each run: a copy of the test swap.toml whose [video.extend] workflow is that file, then --video --extend.
3. Sources: A = ltx-2.5-text_00001_.mp4 (quiet ending). B = a new video with a loud ending, C = a new one with a voice.
4. now, pin1, pin05, guided and both on A and on B, seed 101. Then now and the best two on A, seeds 202 and 303. Then now and the best one on C. Then two more rounds of the best one on A. Last, colors on A, seed 101.
5. measure.py after every run: old frames identical, no click, no gap, loudness, time. Prompts and what counts as better are in README.md.
About 24 videos of about 80 s; Hermes can't answer meanwhile. Stop if MemAvailable stays under 1 GB for 10 s, ComfyUI reports node_errors, or old frames change. Keep every video.
Report the table, the best variant, and the paths for Brice to listen to.

---

## Why

In the rerun of Dec 31 the old video had -48.2 dB in the 2 s before joint 1, but only about -58 dB in
its last second. All three new parts stayed at -60 to -62 dB, though the prompts asked for loud
steps. The workflow holds 2 s of old sound fixed, and nothing makes the new sound follow the prompt
more than that.

| Name | Old sound held | First pass follows the prompt's sound more | Second pass |
| --- | --- | --- | --- |
| `now` | 2 s | no | makes the sound again, as in master |
| `pin1` | 1 s, like Lightricks' own long videos | no | makes the sound again |
| `pin05` | 0.5 s | no | makes the sound again |
| `guided` | 2 s | yes, `audio_cfg` 3 | keeps the first pass' sound |
| `both` | 0.5 s | yes, `audio_cfg` 3 | keeps the first pass' sound |
| `colors` | as `both` | as `both` | as `both`, and undoes the color change that the last old frame shows |

`both` is what the draft pull request holds. The picture is held for 2 s in all of them.

## Before every step

1. Nothing else uses the card: 8081 is idle, nothing runs on 8181, no swap holds
   `/tmp/bloomery-swap.lock`, no ComfyUI is open, and no live agent that isn't a test one.
2. Log memory once a second to disk, not `/tmp`. Stop with Ctrl-C if `MemAvailable` stays under 1 GB
   for 10 seconds. Stop at `node_errors` and report their text.
3. Work in a new folder, `/mnt/extra/video-sound-<date>`. The live `swap.toml` and the live workflows
   folder are not touched: every variant is read from the test folder through a copy of the config.
4. Keep every video. Note which run made which file.

## Runs

5. `python3 sound-test/make.py`. For a run, set `workflow` in the test config's `[video.extend]` to
   `<name>-<seed>.json`; `prompt_node_id = 5` and `video_node_id = 6` stay. The seeds are fixed inside
   the files, so runs with the same seed can be compared.
6. **A new video for comparison** (`--video`, no `--extend`): "A red fox trots across deep snow toward the
   trees in golden sunset light. The camera follows at the same height. Its paws crunch loudly in the snow
   with every step, close to the microphone, louder than the wind." Its level says how loud this model
   makes such steps at all.
7. **Source B** (`--video`): "A blacksmith in a dim forge hammers a glowing iron bar on an anvil, in a steady
   rhythm from the first moment to the last. Sparks fly. The camera stands still. Every hammer blow rings
   out loudly, close to the microphone, over the roar of the fire." Use it only if its last second is within
   6 dB of the rest. Otherwise make it once more, and then go on without B.
8. `now`, `pin1`, `pin05`, `guided`, `both` with seed 101, ten runs:
   - on A: "The fox trots on across the snow toward the trees at the same pace. The camera follows at the
     same height in the same golden sunset light. Its paws crunch loudly in the snow with every step, close
     to the microphone, louder than the wind."
   - on B: "The blacksmith goes on hammering the glowing bar in the same steady rhythm. The camera stands
     still. Every blow rings out loudly, close to the microphone, over the roar of the fire."
9. After each run `python3 sound-test/measure.py OLD NEW`, and note the time of the whole command and the
   lowest `MemAvailable`. `old_frames_identical` must be true each time; stop if it isn't.
10. Rank them (see below). Then on A with seeds 202 and 303: `now` and the best two, six runs.
11. **Source C**, for a voice (`--video`): "A woman with short grey hair looks into the camera in a quiet
    kitchen and speaks in a warm, clear voice: 'I have baked bread in this kitchen every morning for thirty
    years, and I still love the smell.' She keeps talking until the end." Then `now` and the best one, seed
    101, with: "The woman goes on speaking in the same warm, clear voice: 'My daughter learned it here
    too, and now she has a bakery of her own.'" Brice compares the voices.
12. Extend the best one's file from A (seed 101) twice more, with the same variant and seeds 202 and 303 and the
    prompt of A. Old frames identical in both, also the first 121 against the very first video.
13. `colors` on A with seed 101. Compare with `both` of step 8 through the first test's `joint.py`:
    the change of brightness and saturation at the joint, and saturation in the middle of the new part.

## What counts as better

All of these, on A and on B:

- **Louder on A:** the new part is at least 6 dB above `now` with the same seed, and steps can be told
  apart (`separate_hits_in_new`, and look at the waveform). A rise of the hiss alone doesn't count.
- **B stays loud:** its first and last second are within 6 dB of the old video's.
- **Clean joint:** no click, no gap, no jump in the background hiss from the last half second before it to
  the quiet moments after it.
- **No damage:** no distorted, robotic or doubled sound, no loudest moment at 0 dB, sound within 0.1 s of
  the picture, and the picture as good as in `now`.
- **Time:** at most 25 s more than `now`.

If `pin1` and `pin05` do as well as `guided` and `both`, prefer the first two: they take no extra time.
If none is better than `now`, or the new video of step 6 is as quiet too, say so: then the model itself
makes quiet sound, and the answer is to raise the volume instead. Don't tune anything on the PC.

## At the end

The live setup is back and checked with one Hermes text and one picture chat. Report the table (one line a
run: variant, source, seed, dB before and after, hits, click, gap, seconds), the lowest `MemAvailable`, and the
paths of the `now` and best files of A, B and C for Brice to listen to.
