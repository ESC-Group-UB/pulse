# %% [markdown]
# # 01 · From raw echoes to a tongue picture
#
# We want to *watch* a child's tongue move while they speak. A camera can't see it — the
# tongue is hidden inside the mouth — so we use **ultrasound**, the same harmless echo
# imaging used for baby scans. Think of it as **sonar for the tongue**:
#
# - The **probe** (held under the chin) fires a tiny pulse of sound and listens. A surface
#   deeper in the tissue echoes back *later* — that delay tells you how far away it is. One
#   pulse gives a **scanline**: a column of ~412 echo strengths from shallow to deep. That
#   "how far in" axis is called **depth**.
# - The probe fans out **63** of these beams to cover the whole tongue.
#
# So one raw frame is just a **63 × 412 grid of brightness** (63 scanlines × 412 depths),
# and at ~121 frames/second you get a movie. The bright curved streak *is* the surface of
# the tongue. The diagram makes it concrete:

# %%
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import SVG, display

from pulse import paths, io, transforms, viz, exercises
viz.setup_style()

display(SVG(filename=str(paths.REPO_ROOT / "figures" / "ultrasound_geometry.svg")))

# %% [markdown]
# The one catch is that fan shape: the raw `63 × 412` grid lays the beams out as if they
# were parallel, but they actually splay apart. So — like the first step of basically every
# real ultrasound-ML pipeline — we do a little housekeeping: **"unfan"** the grid into a
# normal image (a `polar → Cartesian` transform). We do this once, and then the rest of the
# project is the fun machine-learning part.

# %%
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
# > 🤓 *The math, if you're curious (totally optional — skip it!).* A stored sample at
# > (scanline $i$, depth $j$) sits at angle $\varphi = (i - 31)\,\Delta\theta$ from
# > straight-down and distance $\rho = (j + \text{offset})/\text{ppm}$ from the probe, so in
# > normal $x$–$y$ pixels it lives at $x = \rho\sin\varphi,\; y = \rho\cos\varphi$.
# > "Unfanning" just runs that backwards for every output pixel. The helper handles all of it.
#
# 👉 **Your turn.** Implement **`reconstruct_frame`** in `pulse/exercises.py` (unfan with
# `transforms.polar_to_cartesian`, then rotate so the tongue points up). Re-run this cell.

# %%
tongue_up = exercises.reconstruct_frame(raw[frame_idx], param)   # ← you implement reconstruct_frame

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
