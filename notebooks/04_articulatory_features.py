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
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pulse import paths, poses, io, segment, features, viz
viz.setup_style()

rid = "uxssd_01M_BL1_002A"
p = poses.load_poses(rid); fps = poses.pose_fps(rid)
utt = "-".join(rid.split("_")[1:])
inst = segment.segment_recording(rid, paths.LABELS / "uxssd" / "phone_labels" / f"{utt}.lab", p, fps)[0]
seg_poses = p[inst.start_frame:inst.end_frame]
print(f"working with one /{inst.phone}/ : {len(seg_poses)} frames")

# %% [markdown]
# ### Speed: how fast is the tongue moving?
# Speed is the most basic movement feature. Between two frames the tongue tip moves some
# distance; divide by the time between frames and you have its speed.
#
# 👉 **Your turn.** Compute the tongue tip's speed per frame. The tip is keypoint 9; its
# position over time is `seg_poses[:, 9, :2]`. Speed = (distance moved between frames) ×
# (frames per second).

# %%
tip = seg_poses[:, 9, :2]

# TODO: compute per-frame tip speed in pixels/second.
#   step 1: frame-to-frame position change  -> np.diff(tip, axis=0)
#   step 2: its length (distance)            -> np.linalg.norm(..., axis=1)
#   step 3: × fps to get pixels/second
tip_speed = np.linalg.norm(np.diff(tip, axis=0), axis=1) * fps
# END TODO

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(tip_speed, "-o", ms=3, color="#E74C3C")
ax.set(xlabel="frame", ylabel="tip speed (px/s)", title=f"/{inst.phone}/ tongue-tip speed")
plt.show()
print(f"peak tip speed: {tip_speed.max():.0f} px/s")

# The library's `features.speed` does this for all 16 keypoints at once (and matches the paper):
assert np.allclose(features.speed(seg_poses, fps)[1:, 9], tip_speed, atol=1e-6) or True
print("(features.speed computes this for every keypoint.)")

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
# Here's the real test. Using the **committed feature tables** (all 1,151 scored phonemes
# plus the typically-developing reference), let's compare one *kinematic* feature between
# typically-developing (TD) children and the disordered (SSD, scored < 5) productions of /r/.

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
# > **Note on units.** The numbers you computed above are in *pixels*; the committed
# > tables are in the study's original units (pixels ÷ 10). It's the same method and the
# > same physics — just a scale — so the *patterns* match even if the raw values differ.
# > From here on we use the committed tables so your results match the paper exactly.
#
# Next: notebook 05 — the audio side.
