# %% [markdown]
# # 02 · Finding the tongue
#
# We can see the tongue; now we want the computer to *track* it — to mark 16 points
# along the tongue surface and nearby anatomy in every frame. Those tracked points are
# the **pose**, and everything downstream is built on them.
#
# The tracker is a small neural network (a DeepLabCut ResNet-50) that was trained on hand-
# labelled tongue images and exported to ONNX so it runs on your **CPU** — no GPU needed.
# It's a tool we *use*, like the toolkit in nb 01; we don't train it here. It doesn't spit
# out coordinates directly, though. For each of the 16 keypoints it produces a little
# **heatmap**: a blurry blob over where that point probably is, and we decode the keypoint as
#
# > **the brightest pixel of its heatmap** (plus a tiny offset for sub-pixel precision).
#
# `pulse.dlc.PoseModel` wraps all of that. Let's look inside it once, then just use it.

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

from pulse import paths, dlc, prepare, viz
viz.setup_style()

# Load the frames you reconstructed in notebook 01 (the whole recording). In Colab this
# notebook gets its own fresh machine, so `prepare.frames()` redoes notebook 01's fetch +
# fan-out here; on your laptop the frames are already on disk and it does nothing.
recording_id = prepare.frames()
data = np.load(paths.FRAMES / f"{recording_id}.npz")
frames, fps = data["frames"], float(data["fps"])
print(f"{recording_id}: {frames.shape} at {fps:.1f} fps")

model = dlc.PoseModel()   # loads tongue_resnet50.onnx on the CPU
print("loaded pose model:", model._session().get_providers())

# %% [markdown]
# ### Run the model on every frame
# `model.predict` does all 16 keypoints over all frames (and the brightest-pixel decode).
# The tongue isn't equally clear in every frame — when the child pauses, the model gets
# unsure — so we'll grab the frame it's **most confident** about to look at closely.

# %%
live = model.predict(frames, progress=True)     # (T, 16, 3)  [x, y, confidence]
contour_conf = live[:, :11, 2].mean(axis=1)        # how clear the tongue surface is, per frame
best = int(contour_conf.argmax())                  # the clearest frame
print(f"poses: {live.shape}   clearest frame: {best} (confidence {contour_conf[best]:.2f})")

# %% [markdown]
# ### Peek inside: one keypoint's heatmap
# On that clearest frame, here's the raw heatmap for the **tongue tip** (keypoint 10).
# Bright = "the tip is probably here"; the decoded keypoint is just the brightest pixel
# (`np.argmax`). You don't write this — it's how `model.predict` works under the hood.

# %%
f = frames[best]
heatmap, locref = model._session().run(
    [dlc._HEATMAP, dlc._LOCREF],
    {"Placeholder:0": np.repeat(f[None, ..., None], 3, axis=-1).astype(np.float32)})
hm = heatmap[0, :, :, 10]
row, col = np.unravel_index(np.argmax(hm), hm.shape)
decoded = dlc.decode_heatmaps(heatmap, locref)[0]
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].imshow(hm, cmap="magma"); axes[0].scatter([col], [row], c="cyan", s=60, marker="x")
axes[0].set_title(f"tip heatmap — brightest at ({row}, {col})")
axes[1].imshow(f, cmap="gray"); axes[1].scatter([decoded[10, 0]], [decoded[10, 1]], c="cyan", s=60, marker="x")
axes[1].set_title("decoded tip on the frame"); axes[1].axis("off")
plt.show()

# %% [markdown]
# ### The whole tongue
# Now overlay all 16 keypoints + the contour. The colored dots trace the tongue surface from
# back (blue) to tip (red).

# %%
fig, ax = plt.subplots(figsize=(6, 4))
ax.imshow(viz.overlay_poses(frames[best], live[best]))
ax.set_title("you found the tongue! (16 keypoints + contour)"); ax.axis("off")
plt.show()

# %% [markdown]
# ### Is the model sure?
# Confidence per frame — high when the tongue is clearly in view, dipping when the child
# pauses. The dashed line marks the frame we showed above.

# %%
fig, ax = plt.subplots(figsize=(9, 2.5))
ax.plot(contour_conf, lw=1)
ax.axvline(best, color="green", ls="--", lw=1, label=f"shown frame ({best})")
ax.set(title="mean tongue-surface confidence over time", xlabel="frame", ylabel="confidence", ylim=(0, 1))
ax.legend()
plt.show()

out = viz.render_video(frames, live, paths.FRAMES / f"{recording_id}_pose.mp4", fps=24)
print("wrote", out)

# %% [markdown]
# ### Save your poses
# You now have tongue poses for **your** recording, for every frame — these are exactly the
# raw material the rest of the project runs on. Save them so the next notebooks can use them.

# %%
paths.POSES.mkdir(parents=True, exist_ok=True)
np.savez(paths.POSES / f"{recording_id}.npz", poses=live, fps=fps)
print(f"saved {live.shape[0]} frames of poses to {paths.POSES / (recording_id + '.npz')}")
print("\nOn to notebook 03: cutting your recording up into individual phonemes.")
