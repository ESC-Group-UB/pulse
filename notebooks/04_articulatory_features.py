# %% [markdown]
# # 04 · Describing tongue movement with numbers
#
# This is the heart of PULSE. A classifier can't watch a tongue video — it needs a fixed
# list of numbers per phoneme. The trick is to choose numbers that are **interpretable**:
# you can say in plain words what each one means. We compute three families:
#
# - **kinematic** — how the tongue *moves*: speed, jerk (un-smoothness), path length,
#   displacement, "normalized jerk" (a smoothness score). *These turn out to be the ones
#   that generalize across children.*
# - **spatial** — the tongue's *shape*: length, height, spread, tip-to-dorsum distance,
#   curvature.
# - **contour** — finer shape detail: DFT coefficients, MCI (how curved), NINFL (how many
#   bends).
#
# Each is computed per frame, then summarized into the 5 time-bins from notebook 03.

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
import pandas as pd
import matplotlib.pyplot as plt

from pulse import paths, poses, io, prepare, segment, features, viz
viz.setup_style()

# The poses you computed in notebook 02 — or the copy we ship, if you're starting here.
rid = prepare.poses()
p = poses.load_poses(rid); fps = poses.pose_fps(rid)
corpus = rid.split("_")[0]; utt = "-".join(rid.split("_")[1:])
inst = segment.segment_recording(rid, paths.LABELS / corpus / "phone_labels" / f"{utt}.lab", p, fps)[0]
seg_poses = p[inst.start_frame:inst.end_frame]
print(f"working with one /{inst.phone}/ : {len(seg_poses)} frames")

# %% [markdown]
# ### Speed: how fast is the tongue moving?
# Speed is the most basic movement feature. Between two frames the tongue tip moves some
# distance; divide by the time between frames and you have its speed.
#
# 👉 **Your turn.** Fill in `keypoint_speed` below. The tip is keypoint 9; its position over
# the phoneme is `seg_poses[:, 9, :2]`, an array of `(x, y)` per frame. Run it — the
# `assert`s check your answer (including: a tongue that never moves should have speed 0).

# %%
tip = seg_poses[:, 9, :2]   # (T, 2): the tongue tip's (x, y) each frame

def keypoint_speed(positions, fps):
    """Speed of one keypoint over time, in pixels per second.

    `positions` is (T, 2) — an (x, y) per frame. Steps:
      1. how far it moved between consecutive frames -> np.diff(positions, axis=0)
      2. the length (distance) of each move           -> np.linalg.norm(..., axis=1)
      3. × fps to turn 'pixels per frame' into 'pixels per second'
    Return a (T-1,) array of speeds.
    """
    # BEGIN SOLUTION
    return np.linalg.norm(np.diff(positions, axis=0), axis=1) * fps
    # END SOLUTION

tip_speed = keypoint_speed(tip, fps)

# ✅ self-check
assert len(tip_speed) == len(tip) - 1, "you should get one speed per gap between frames (so T-1 of them)"
assert (tip_speed >= 0).all(), "speed can't be negative — did you take the length with np.linalg.norm?"
assert np.allclose(keypoint_speed(np.zeros((5, 2)), fps), 0), "a keypoint that never moves should have speed 0"

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(tip_speed, "-o", ms=3, color="#E74C3C")
ax.set(xlabel="frame", ylabel="tip speed (px/s)", title=f"/{inst.phone}/ tongue-tip speed")
plt.show()
print(f"✓ peak tip speed during this /{inst.phone}/: {tip_speed.max():.0f} px/s")
print("(the library's features.speed does the same for all 16 keypoints at once.)")

# %% [markdown]
# ### The full feature vector
# `features.extract_phoneme_features` runs every feature, bins them, and adds whole-gesture
# summaries — the same recipe that built the committed tables. One phoneme → ~239 numbers.

# %%
vec = features.extract_phoneme_features(seg_poses, fps)
print(f"one phoneme -> {len(vec)} features. A few of them:")
for k in ["bin0_speed_tip_mean", "bin4_speed_tip_mean", "path_length_tip",
          "normalized_jerk_tip", "bin2_mci_mean", "tip_excursion"]:
    print(f"   {k:24s} = {vec[k]:.3f}")

# %% [markdown]
# ### Do these features separate typical from disordered speech?
# You just computed features for **one** phoneme from **one** recording. To answer the real
# question we need them for *everyone*. Running the pose model + this feature extraction on all
# **1,151** scored phonemes from **9 children** would take hours and hundreds of GB of raw
# data — so we **precomputed** those for you (exactly the way you just did by hand) and ship
# them in `data/features/`. From here on we use those.
#
# Let's compare one *kinematic* feature between typically-developing (TD) children and the
# disordered (SSD, scored < 5) productions of /r/.

# %%
ssd = pd.read_parquet(paths.FEATURES / "phoneme_features.parquet")
td = pd.read_parquet(paths.FEATURES / "uxtd_phoneme_features.parquet")
feat = "normalized_jerk_tip"   # movement smoothness — higher = jerkier

td_r = td[(td.phone == "r")][feat].dropna()
ssd_r = ssd[(ssd.phone == "r") & (ssd.primary_score < 5)][feat].dropna()

fig, ax = plt.subplots(figsize=(7, 3))
bins = np.linspace(0, np.percentile(pd.concat([td_r, ssd_r]), 95), 30)
ax.hist(td_r, bins=bins, alpha=0.6, color=viz.TD_COLOR, density=True, label=f"TD /r/ (n={len(td_r)})")
ax.hist(ssd_r, bins=bins, alpha=0.6, color=viz.SSD_COLOR, density=True, label=f"SSD /r/ (n={len(ssd_r)})")
ax.set(xlabel="tip normalized jerk (un-smoothness)", ylabel="density",
       title="disordered /r/ tends to be jerkier"); ax.legend()
plt.show()

# %% [markdown]
# Disordered /r/ is jerkier — a real, interpretable difference in *how the tongue moves*. (Your
# own hand-computed numbers earlier are at a slightly different scale than the precomputed table,
# but it's the same method and the same patterns.)
#
# Next: notebook 05 — the audio side.
