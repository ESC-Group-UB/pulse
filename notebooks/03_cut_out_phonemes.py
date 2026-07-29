# %% [markdown]
# # 03 · Cutting out phonemes
#
# A whole recording is a sentence ("bread duck giraffe five"). But the clinicians scored
# *individual sounds* — specifically **/r/, /k/, /g/** (these are commonly hard for kids).
# So we need to chop the recording into one short clip per target sound.
#
# Luckily someone already lined up *which sound happens when* — the **forced-aligned
# labels** (`.lab` files). Each line says "from 1.20 s to 1.27 s, the child said /r/".
# We convert those times to frame numbers and slice the pose array.
#
# We also cut each phoneme into **5 equal time-bins** (first 20%, next 20%, ...). Different
# phonemes last different amounts of time; binning gives every one the same-size summary
# so we can compare them.
#
# We use **the poses you computed in notebook 02** — your own work, all the way through.

# %%
# --- Google Colab bootstrap (no-op anywhere else) ---
PULSE_REPO   = "https://github.com/ESC-Group-UB/pulse.git"
PULSE_BRANCH = "solutions"   # build step rewrites this to "main" for the student branch
import sys, os, subprocess
if "google.colab" in sys.modules:
    if os.path.isdir("/content/pulse"):
        # This runtime may already hold a clone from a notebook you opened earlier. Bring it up
        # to date rather than trusting it — a stale one is missing whatever landed since, which
        # surfaces as a baffling ImportError further down. Only *tracked* files are touched, so
        # recordings you fetched and frames you computed are left alone.
        os.chdir("/content/pulse")
        subprocess.run(["git", "fetch", "origin", PULSE_BRANCH], check=True)
        subprocess.run(["git", "checkout", "--force", "-B", PULSE_BRANCH,
                        f"origin/{PULSE_BRANCH}"], check=True)
    else:
        subprocess.run(["git", "clone", "--branch", PULSE_BRANCH, PULSE_REPO,
                        "/content/pulse"], check=True)
        os.chdir("/content/pulse")
    subprocess.run("apt-get -qq install -y rsync", shell=True, check=True)
    # The clone leaves a small text pointer where the 97 MB pose model should be (it is a Git
    # LFS object). Fetch the real bytes over plain HTTPS — media.githubusercontent.com serves
    # LFS content — so Colab needs no working git-lfs.
    model = "data/weights/tongue_resnet50.onnx"
    if not os.path.exists(model) or os.path.getsize(model) < 1_000_000:
        host = PULSE_REPO.replace("github.com", "media.githubusercontent.com/media")
        subprocess.run(["curl", "-fsSL", "-o", model,
                        f"{host.removesuffix('.git')}/{PULSE_BRANCH}/{model}"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", "."], check=True)
    print("Colab environment ready.")

# %%
import numpy as np
import matplotlib.pyplot as plt

from pulse import paths, poses, io, prepare, segment, viz
viz.setup_style()

# The recording you processed in notebooks 01–02 — or, if you're starting here (say you
# opened this notebook straight from its Colab badge, on a fresh machine), the copy of its
# poses we ship in `data/poses/`. Either way you get a recording id back.
rid = prepare.poses()
p = poses.load_poses(rid)
fps = poses.pose_fps(rid)

# Its phoneme labels (we ship these; utt id uses hyphens: uxssd_01M_BL1_002A -> 01M-BL1-002A).
corpus = rid.split("_")[0]
utt = "-".join(rid.split("_")[1:])
lab_path = paths.LABELS / corpus / "phone_labels" / f"{utt}.lab"
all_labels = io.read_lab(lab_path)
print(f"{rid}: {len(p)} frames @ {fps:.1f} fps; {len(all_labels)} phoneme labels")
print("first few labels:", [(round(s.start_s, 2), s.phoneme) for s in all_labels[:8]])

# %% [markdown]
# ### Where are the target sounds?
# Let's draw the whole recording as a timeline and highlight every /r/, /k/, /g/.

# %%
colors = {"r": "#E74C3C", "k": "#3498DB", "g": "#2ECC71"}
fig, ax = plt.subplots(figsize=(11, 1.6))
for seg_ in all_labels:
    if seg_.phoneme in colors:
        ax.axvspan(seg_.start_s, seg_.end_s, color=colors[seg_.phoneme], alpha=0.8)
        ax.text(seg_.mid_s, 0.5, seg_.phoneme, ha="center", va="center", fontweight="bold")
ax.set(xlim=(0, len(p) / fps), yticks=[], xlabel="time (s)", title=f"{rid}: target phonemes")
plt.show()

# %% [markdown]
# ### Slice one phoneme out
# 👉 **Your turn — your first bit of code!** A phoneme happens from `start_s` to `end_s`
# *seconds*, but the poses are indexed by *frame number*. The video runs at `fps` frames per
# second, so a frame number is just `seconds × fps`, rounded down to a whole frame. Fill in
# the body of `seconds_to_frames` below, then run the cell — the `assert` checks your answer.

# %%
target = next(s for s in all_labels if s.phoneme == "r")   # the first /r/ in this recording
print(f"/r/ runs {target.start_s:.3f}–{target.end_s:.3f} s, at {fps:.0f} frames/sec")

def seconds_to_frames(start_s, end_s, fps, n_total):
    """Convert a phoneme's start/end time (seconds) to start/end frame indices.

    Steps:
      1. frame number = int(time_in_seconds * fps)   ← int() rounds down to a whole frame
      2. keep both indices inside the recording: between 0 and n_total
      3. make sure end is at least start + 1 (so the slice has ≥ 1 frame)
    Return (start_frame, end_frame); end is exclusive, like a Python slice p[start:end].
    """
    # BEGIN SOLUTION
    start_frame = max(0, min(int(start_s * fps), n_total - 1))
    end_frame = max(start_frame + 1, min(int(end_s * fps), n_total))
    return start_frame, end_frame
    # END SOLUTION

start_frame, end_frame = seconds_to_frames(target.start_s, target.end_s, fps, len(p))
segment_poses = p[start_frame:end_frame]

# ✅ self-check — does your answer make sense?
assert 0 <= start_frame < end_frame <= len(p), "frame indices are out of order or out of range"
assert abs((end_frame - start_frame) / fps - target.duration_s) < 0.05, \
    "the number of frames doesn't match the phoneme's duration — check the '× fps' step"
print(f"✓ nice! sliced frames {start_frame}–{end_frame}  →  {len(segment_poses)} frames of /r/")

# The helper does exactly this (plus a length check) for all targets:
instances = segment.segment_recording(rid, lab_path, p, fps)
print(f"\nsegment_recording found {len(instances)} target-phoneme instances:")
for inst in instances:
    print(f"   /{inst.phone}/  frames {inst.start_frame}-{inst.end_frame}  ({inst.n_frames} frames)")

# %% [markdown]
# ### The 5 time-bins
# Within one phoneme, the tongue moves. Splitting into 5 bins lets us describe *the
# shape of that movement* (e.g. "fast at the start, slow at the end"). Here are the bin
# boundaries for our /r/, drawn on the tongue-tip's vertical position over the phoneme.

# %%
bins = segment.bin_boundaries(start_frame, end_frame, n_bins=5)
tip_y = (segment_poses[:, 9, 1] + segment_poses[:, 10, 1]) / 2

fig, ax = plt.subplots(figsize=(8, 3))
t = np.arange(start_frame, end_frame)
ax.plot(t, tip_y, "-o", ms=3, color="#E74C3C")
for i, (bs, be) in enumerate(bins):
    ax.axvspan(bs, be, color=viz.SCORE_COLORS[5] if i % 2 else "#ddd", alpha=0.25)
    ax.text((bs + be) / 2, tip_y.max(), viz.BIN_NAMES[i], ha="center", fontsize=8)
ax.set(xlabel="frame", ylabel="tongue-tip height (px, ↓ is up)", title="/r/ split into 5 time-bins")
ax.invert_yaxis()
plt.show()

print("Next: notebook 04 — turning these little clips into numbers.")
