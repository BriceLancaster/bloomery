# Check of the reworked sound, Dec 31, 2026, 09:46 UTC

As the PC session reported it (data to check). Draft 92 at b9b4b4c, branch video/extend-sound-check at 3dabb35. dB per
stereo channel: the last 4 s of the old part, then the new part.

| Variant | Source | Before | After | Peak | Note |
|---|---|---|---|---|---|
| guided | fox | -51.7 | -53.2 | 0.02 | stopped by the limit of 6 dB up |
| both | fox | -51.8 | -51.5 | 0.03 | |
| guided | voice | -20.5 | -20.3 | 0.32 | pitch 203 Hz, as in the original |
| both | voice | -20.5 | -20.7 | 0.31 | pitch 211 Hz |
| guided | train | -22.4 | -22.0 | 0.85 | a second locomotive comes in |
| both | train | -22.4 | -24.1 | 0.87 | stopped by the limit on peaks |
| guided, round 2 | train | -21.8 | -22.5 | 0.82 | |
| guided, round 2 | voice | -19.8 | -20.3 | 0.32 | pitch 186 Hz, timbre less alike |

- All eight: no gap or click at the joint, old frames identical, nothing over full scale, the model ran once, 80 to 82 s.
- `guided` was picked, on a near tie. It is what draft 92 holds, so no code changes.
- Brice listened to `ltx-2.5-longer_00039_.mp4` (voice, two rounds): "Voice is good enough" (09:55 UTC).

Weak spots:

- The voice drifts in round 2.
- About 0.6 s of complete silence after the first voice joint with `guided`.
- The second locomotive may come from the test prompt's "keeps coming". That is a guess.
- A quiet fox gets at most 6 dB more, so it can stay 1 to 2 dB quieter.

**Colors: not reported in this check.** The correction was measured in the earlier test (saturation step 1.0 without
it, 0.19 with it), but there with `both`. To measure it here, no new video and no card is needed. On the PC, run the first
test's `joint.py` on the finished files: the fox and the train with `guided` (seed 101), each against its old video, and
the train's second round. Report the change of brightness and saturation at the joint, and saturation in the middle of the
new part.

**`measure.py` was wrong for stereo.** It let ffmpeg mix to mono, which reads up to 1.41 times (3 dB) too high. Fixed on
the check branch after this run. The levels and the shares over full scale in `extend-sound-results.md` come from the old script.
