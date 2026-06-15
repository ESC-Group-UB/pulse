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
import numpy as np
import matplotlib.pyplot as plt

from pulse import paths, dlc, poses, viz
viz.setup_style()

# Load the frames you reconstructed in notebook 01.
frame_files = sorted(paths.FRAMES.glob("*.npy"))
assert frame_files, "No frames — run notebook 01 first."
frames = np.load(frame_files[0])
print(f"{frame_files[0].stem}: {frames.shape}")

model = dlc.PoseModel()   # loads tongue_resnet50.onnx on the CPU
print("loaded pose model:", model._session().get_providers())

# %% [markdown]
# ### Peek inside: one keypoint's heatmap
# Let's run the network on a single frame and look at the raw heatmap for the **tongue
# tip** (keypoint 10). Bright = "the tip is probably here", and the decoded keypoint is just
# the brightest pixel (`np.argmax`). You don't have to write this — it's how the provided
# `model.predict` works under the hood.

# %%
sess = model._session()
f = frames[len(frames) // 2]
rgb = np.repeat(f[None, ..., None], 3, axis=-1).astype(np.float32)
heatmap, locref = sess.run([dlc._HEATMAP, dlc._LOCREF], {"Placeholder:0": rgb})
print("heatmap shape (batch, h, w, 16 keypoints):", heatmap.shape)

tip_channel = 10
hm = heatmap[0, :, :, tip_channel]
row, col = np.unravel_index(np.argmax(hm), hm.shape)   # brightest pixel = the tip

# The decoder scales that grid location back up to image pixels (stride 8) + offset.
decoded = dlc.decode_heatmaps(heatmap, locref)[0]   # (16, 3)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].imshow(hm, cmap="magma"); axes[0].scatter([col], [row], c="cyan", s=60, marker="x")
axes[0].set_title(f"tip heatmap — brightest at ({row}, {col})")
axes[1].imshow(f, cmap="gray")
axes[1].scatter([decoded[tip_channel, 0]], [decoded[tip_channel, 1]], c="cyan", s=60, marker="x")
axes[1].set_title("decoded tip on the frame"); axes[1].axis("off")
plt.show()

# %% [markdown]
# ### Run the whole tongue, every frame
# `model.predict` does all 16 keypoints over all frames (and the decode). Then we
# overlay the contour. The colored dots trace the tongue surface from back (blue) to
# tip (red).

# %%
live = model.predict(frames)     # (T, 16, 3)  [x, y, confidence]
print("poses:", live.shape, " median confidence:", np.median(live[:, :, 2]).round(2))

mid = len(frames) // 2
fig, ax = plt.subplots(figsize=(6, 4))
ax.imshow(viz.overlay_poses(frames[mid], live[mid]))
ax.set_title("you found the tongue! (16 keypoints + contour)"); ax.axis("off")
plt.show()

# %% [markdown]
# ### Is the model sure?
# The confidence tells us how certain the model is per frame. It should be high (near 1)
# while the tongue is clearly in view.

# %%
fig, ax = plt.subplots(figsize=(9, 2.5))
ax.plot(live[:, :11, 2].mean(axis=1), lw=1)
ax.set(title="mean tongue-surface confidence over time", xlabel="frame", ylabel="confidence", ylim=(0, 1))
plt.show()

# Save a pose-overlay video to watch.
out = viz.render_video(frames, live, paths.FRAMES / f"{frame_files[0].stem}_pose.mp4", fps=24)
print("wrote", out)

# %% [markdown]
# ### You just remade our data
# For the rest of the project we use **precomputed** poses for the whole study (1,151
# scored phonemes across 9 children) — re-running the model over all of them would take
# a while and need all the raw data. They were made with this exact model. Here's the
# committed pose for this recording next to the one you just computed — nearly identical.

# %%
try:
    committed = poses.load_poses(frame_files[0].stem)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.imshow(frames[mid], cmap="gray")
    ax.scatter(live[mid, :11, 0], live[mid, :11, 1], c="cyan", s=40, label="your live poses")
    ax.scatter(committed[mid, :11, 0], committed[mid, :11, 1], c="red", s=14, label="committed poses")
    ax.legend(); ax.set_title("live (you) vs committed — they line up on the tongue"); ax.axis("off")
    plt.show()
except FileNotFoundError:
    print("(no committed pose shipped for this particular recording — that's fine.)")

print("\nOn to notebook 03: cutting out individual phonemes.")
