"""python3 measure.py OLD.mp4 NEW.mp4: one line of numbers on a video that was made longer.
Needs ffmpeg and numpy, nothing else, and changes no file."""
import json, subprocess, sys
import numpy as np
SR = 48000

def run(*a): return subprocess.run(a, capture_output=True, check=True).stdout
def frames(p): return int(run("ffprobe", "-v", "error", "-count_frames", "-select_streams", "v", "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", p).decode().strip().strip(","))
def lengths(p): return [float(s["duration"]) for s in sorted(json.loads(run("ffprobe", "-v", "error", "-show_entries", "stream=codec_type,duration", "-of", "json", p))["streams"], key=lambda s: s["codec_type"])]
def md5(p, n): return run("ffmpeg", "-v", "error", "-i", p, "-map", "0:v", "-frames:v", str(n), "-f", "md5", "-").decode().strip()
def sound(p):
    """One row a sample, one column a channel. ffmpeg's own mix to mono reads up to 1.41 times too high."""
    n = int(run("ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels", "-of", "csv=p=0", p).decode().strip().strip(","))
    return np.frombuffer(run("ffmpeg", "-v", "error", "-i", p, "-vn", "-ar", str(SR), "-f", "f32le", "-"), np.float32).reshape(-1, n)
def db(x): return round(float(20 * np.log10(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-9)), 1)

old, new = sys.argv[1:3]
n, m = frames(old), frames(new)
snd, pic = lengths(new)
joint = run("ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "frame=pts_time", "-of", "csv=p=0", new).decode().replace(",", "").split()
t = float(sorted(joint, key=float)[n])
every = sound(new); j = int(t * SR); a = every.mean(axis=1); after = a[j:]  # the joint is looked at in mono
ms = SR // 1000
env = np.array([np.sqrt(np.mean(after[i:i + 10 * ms] ** 2)) for i in range(0, len(after) - 10 * ms, 10 * ms)]) + 1e-9
floor = np.median(env)
loud = env > floor * 10 ** (10 / 20)
hits = int(np.sum(loud[1:] & ~loud[:-1]))
step = np.abs(np.diff(a))
near, around = step[j - 5 * ms:j + 5 * ms].max(), np.quantile(step[max(0, j - SR):j + SR], 0.9999)
# A gap: 8 ms or more within 60 ms of the joint, quieter than nearly all of the seconds around it.
def fives(lo, hi): return np.array([20 * np.log10(np.sqrt(np.mean(a[i:i + 5 * ms] ** 2)) + 1e-9) for i in range(max(0, lo), hi - 5 * ms, ms)])
def quiet(x): return np.quantile(x, 0.05)
limit = min(quiet(fives(j - SR, j - 60 * ms)), quiet(fives(j + 60 * ms, j + SR))) - 6
gap = most = 0; at = None
for k, low in enumerate(fives(j - 60 * ms, j + 60 * ms) < limit):
    gap = gap + 1 if low else 0
    if gap > most: most, at = gap, k - gap + 1 - 60
most = most + 4 if most else 0  # each window is 5 ms long
print(json.dumps({
    "frames": [n, m], "old_frames_identical": md5(old, n) == md5(new, n), "sound_minus_picture_s": round(snd - pic, 3),
    "db_old_whole": db(every[:j]), "db_last_2s_before": db(every[max(0, j - 2 * SR):j]), "db_last_half_s_before": db(every[j - SR // 2:j]),
    "db_first_half_s_after": db(every[j:j + SR // 2]), "db_new_whole": db(every[j:]), "db_new_loudest_50ms": max(db(every[j:][i:i + 50 * ms]) for i in range(0, len(after) - 50 * ms, 25 * ms)),
    "db_new_each_second": [db(every[j:][i:i + SR]) for i in range(0, len(after) - SR // 2, SR)], "separate_hits_in_new": hits,
    "click_at_joint": bool(near > 2 * around and near > 0.002), "sharpest_step_at_joint": round(float(near), 5), "usual_sharpest": round(float(around), 5),
    "gap_at_joint": most >= 8, "gap_ms": most, "gap_starts_ms": at,
    "db_last_4s_before": db(every[max(0, j - 4 * SR):j]), "db_change_wanted": round(db(every[max(0, j - 4 * SR):j]) - db(every[j:]), 1),
    "peak_new": round(float(np.abs(every[j:]).max()), 3), "percent_over_full_scale": round(100 * float(np.mean(np.abs(every[j:]) > 1)), 2),
    "db_hiss_before_and_after": [round(float(quiet(fives(j - SR, j - 60 * ms))), 1), round(float(quiet(fives(j + 60 * ms, j + SR))), 1)]}))
