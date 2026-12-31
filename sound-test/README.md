# Reworked sound of a longer video: a short check on the PC

For the Claude Code session on Brice's PC. **This check needs Brice's own yes.** It isn't a yes to going live,
merging or installing anything. It replaces the 24-video test of Dec 31, 09:07 UTC.

## Card version

TEST ONLY: check the reworked sound of longer videos (draft pull request 92). Nothing goes live. No merge, push, install, download or custom node; the installed bloomery-swap, swap.toml, workflows folder, daemon and Basalt stay as they are.
Files: bloomery branch video/extend-sound-check, folder sound-test: README.md (these steps), make.py, measure.py.
1. No card needed: measure.py on the live train videos (ltx-2.5-text_00010_, longer_00029_, longer_00030_).
2. Build bloomery-swap from that branch in its own folder. Test config: a copy of swap.toml, its [video.extend] workflow a file from make.py, plus the [video.extend.sound] table.
3. Seed 101, --video --extend, from three old test videos: A the fox (ltx-2.5-text_00001_), C the voice, T the train (ltx-2.5-text_00010_). Each with guided and with both: 6 videos.
4. Then a second round of the better one, seed 202, on T and C: 2 videos.
5. measure.py after each: old frames identical, no gap, no click, loudness as README.md says, nothing over full scale. The model's sampling must run once per video, not twice.
8 videos of about 80 s; Hermes can't answer meanwhile. Stop if MemAvailable stays under 1 GB for 10 s, ComfyUI reports node_errors, or old frames change. Keep every video.
Report the table, the better variant, and the files for Brice to listen to.

---

## What changed since the last test

- **Loudness:** the swap runs the workflow up to the sound, measures the old and the new part, and has ComfyUI
  turn the new one up (6 dB at most) or down (12 dB at most) before it saves the video. The new part should
  be as loud as the last 4 s of the old one, with peaks at -1 dB or lower.
- **Gap:** the old and the new sound are joined first and encoded once.
- **Colors:** the correction that worked at the joint in the last test is part of the workflow.
- `guided` holds 2 s of old sound and is what the draft holds. `both` holds 0.5 s. Both follow the prompt more closely
  in the first pass. `guided` has never been tried on a voice.

## Before the runs

1. Nothing else uses the card: 8081 is idle, nothing runs on 8181, no swap holds `/tmp/bloomery-swap.lock`, no ComfyUI
   is open, and no live agent that isn't a test one.
2. Log memory once a second to disk, not `/tmp`. Stop with Ctrl-C if `MemAvailable` stays under 1 GB for 10 seconds.
   Stop at `node_errors` and report their text.
3. Work in a new folder, `/mnt/extra/video-sound-check-<date>`. `cargo build --locked --release -p bloomery-swap`
   there, from this branch. Nothing is installed.
4. `python3 sound-test/make.py` writes `guided` and `both`, with seeds 101 and 202. The test config is a copy of
   `swap.toml` whose `[video.extend]` names one of these files, plus:

```toml
[video.extend.sound]
frames_node_id = 64
old_node_id = 72
new_node_id = 73
volume_node_id = 68
```

## Runs

5. `python3 sound-test/measure.py OLD NEW` on the train videos made through Hermes today: 10 and 29, then 29 and 30.
   This shows where the train got quiet: in the old part, at the joint, or in the new part.
6. Six videos with seed 101, `guided` and `both` on each of:
   - **A**, the fox, `ltx-2.5-text_00001_.mp4`: "The fox trots on across the snow toward the trees at the same pace.
     The camera follows at the same height in the same golden sunset light. Its paws crunch loudly in the snow
     with every step, close to the microphone, louder than the wind."
   - **C**, the voice of the last test: "The woman goes on speaking in the same warm, clear voice: 'My daughter
     learned it here too, and now she has a bakery of her own.'"
   - **T**, the train, `ltx-2.5-text_00010_.mp4`: "The steam train keeps coming along the track at the same speed, close to
     the camera. Its engine chuffs loudly in a steady rhythm, as loud as before." If the train has already left the
     picture at the end of the old video, use the prompt that Hermes used for `longer_00029_`.
7. After each run: `measure.py`, the time of the whole command, the lowest `MemAvailable`, and any line in which the swap
   says that the new part "keeps its own loudness". In ComfyUI's log, count the sampling passes: two progress bars per
   video (first and second pass), not four. Four would mean that ComfyUI threw its results away for lack of
   memory and made them twice: the video is still right, but takes a minute longer.
8. The better variant once more, seed 202, on its own T and C files.

## What has to hold

In all eight:

- `old_frames_identical` true, `gap_at_joint` false, `click_at_joint` false, sound within 0.1 s of the picture.
- `percent_over_full_scale` 0 and `peak_new` at most 1.
- `db_change_wanted` within 1 dB of 0. More is right only where a limit was reached: say which. Above 0, the new
  part is still too quiet after 6 dB more, or a peak stopped it. Below 0, it was over 12 dB too loud.
- At most 15 s more than the last test's 80 s, and `MemAvailable` never under 2 GB.

Then to choose between the two:

- **Voice (C):** same voice and clear words. This one decides, because `both` hears little of the old voice.
- **Fox (A):** steps can be told apart, and the hiss doesn't jump: `db_hiss_before_and_after` within 6 dB.
- **Train (T):** round 2 is no quieter than round 1.
- If they are equal, `guided`, because the draft holds it already.

With the first test's `joint.py`, on A and T: the change of brightness and saturation at the joint. The saturation step was
1.0 without the correction and 0.19 with it. Don't tune anything on the PC.

## At the end

The live setup is back and checked with one Hermes text and one picture chat. Report one line a video (variant, source,
seed, dB before and after, dB change still wanted, peak, gap, click, seconds), the train's numbers of step 5, the lowest
`MemAvailable`, the better variant, and the files of A, C and T for Brice to listen to.
