# %% [markdown]
# # 01 · From raw echoes to a tongue picture
#
# The `.ult` file isn't a picture yet. The ultrasound probe sends out 63 thin beams
# ("scanlines") in a **fan** shape and records an echo strength at 412 depths along
# each one. So one raw frame is a `63 × 412` grid — but if you just `imshow` it, it
# looks squashed and wrong, because the beams actually splay out like a hand-fan.
#
# To get a real tongue image we **"unfan"** it: for every pixel in the output picture
# we figure out which (beam angle, depth) it corresponds to and copy the echo there.
# That's the `polar → Cartesian` transform. Let's see it.

# %%
import numpy as np
import matplotlib.pyplot as plt

from pulse import paths, io, transforms, viz
viz.setup_style()

# Grab a recording you fetched in notebook 00.
ult_files = sorted(paths.RAW.rglob("*.ult"))
assert ult_files, "No raw data — run notebook 00 (the fetch cell) first."
stem = ult_files[0].with_suffix("")
# Build the full recording id from the path: data/raw/uxssd/01M/BL1/002A -> uxssd_01M_BL1_002A
recording_id = "_".join(stem.relative_to(paths.RAW).parts)
param = io.read_param(stem.with_suffix(".param"))
raw = io.read_ult(stem.with_suffix(".ult"), param)
print(f"{recording_id}: {len(raw)} frames of shape {raw.shape[1:]} (scanlines × depth)")

# %% [markdown]
# ### The raw frame looks wrong
# Here's a single raw frame plotted as-is. You can sort of see structure, but the
# proportions are all off — this is "polar" data pretending to be a rectangle.

# %%
frame_idx = len(raw) // 2
fig, ax = plt.subplots(figsize=(3, 5))
ax.imshow(raw[frame_idx].T, cmap="gray", aspect="auto")
ax.set(title="raw .ult frame (polar)", xlabel="scanline (beam)", ylabel="depth")
plt.show()

# %% [markdown]
# ### Unfan it
# The helper `transforms.polar_to_cartesian` does the geometry for you, using the probe
# settings from the `.param` file. It returns the image with the probe at the *top*; for
# the tongue to point **up** the way clinicians view it, we rotate 90° counter-clockwise.
#
# 👉 **Your turn.** Reconstruct the Cartesian frame and rotate it so the tongue points up.

# %%
# TODO: (1) call transforms.polar_to_cartesian on raw[frame_idx] with the probe geometry
#           from `param` (NumVectors, PixPerVector, Angle, ZeroOffset) and pixels_per_mm=1.0;
#       (2) rotate the result 90° counter-clockwise with np.rot90(..., 1) so the tongue is up.
cart = transforms.polar_to_cartesian(
    raw[frame_idx],
    num_vectors=int(param["NumVectors"]),
    pix_per_vector=int(param["PixPerVector"]),
    angle=float(param["Angle"]),
    zero_offset=float(param["ZeroOffset"]),
    pixels_per_mm=1.0,
)[0]
tongue_up = np.rot90(cart, 1)
# END TODO

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].imshow(raw[frame_idx].T, cmap="gray", aspect="auto"); axes[0].set_title("raw (polar)")
axes[1].imshow(tongue_up, cmap="gray"); axes[1].set_title(f"reconstructed (Cartesian) {tongue_up.shape}")
for a in axes: a.axis("off")
plt.show()

# %% [markdown]
# 🎉 That bright curved band is the surface of the tongue. The black notch at the
# bottom-center is the probe under the chin; the tongue arches above it.
#
# ### Make a few frames into a little movie
# Reconstruct a batch of frames and save them for notebook 02 (where we'll find the
# tongue keypoints). We also write a short mp4 so you can watch the tongue move.

# %%
N = min(150, len(raw))
batch = transforms.polar_to_cartesian(
    raw[:N], num_vectors=int(param["NumVectors"]), pix_per_vector=int(param["PixPerVector"]),
    angle=float(param["Angle"]), zero_offset=float(param["ZeroOffset"]), pixels_per_mm=1.0,
)
frames = np.stack([np.rot90(f, 1) for f in batch]).astype(np.uint8)
print("reconstructed frames:", frames.shape)

# Save for notebook 02 (named by the full recording id so nb 02 can find its poses).
paths.FRAMES.mkdir(parents=True, exist_ok=True)
np.save(paths.FRAMES / f"{recording_id}.npy", frames)

out = viz.render_video(frames, None, paths.FRAMES / f"{recording_id}_raw.mp4", fps=24)
print("wrote", out)

fig, ax = plt.subplots(figsize=(5, 3)); ax.imshow(frames[len(frames)//2], cmap="gray")
ax.set_title("one reconstructed frame — the tongue is the bright arch"); ax.axis("off"); plt.show()
