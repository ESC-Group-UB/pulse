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
from tqdm.auto import tqdm
from IPython.display import SVG, display

# the dataset's toolkit does the file reading AND the signal processing for us
from ustools.read_core_files import read_ultrasound_file, parse_parameter_file
from ustools.transform_ultrasound import transform_ultrasound

from pulse import paths, prepare, viz
viz.setup_style()

display(SVG(filename=str(paths.REPO_ROOT / "figures" / "ultrasound_geometry.svg")))

# %% [markdown]
# The catch is how it's stored: the raw `63 × 412` grid is the 63 beams **stacked
# side-by-side in a rectangle**, as if they were parallel — but the probe actually sprays
# them out in a *fan*. So before any ML we have to **fan the beams out** into their real
# positions (a `polar → Cartesian` transform). This is exactly the kind of fiddly,
# already-solved signal processing you should **not** reinvent — the dataset's `ustools`
# toolkit has a `transform_ultrasound` function that does it. We just call it.

# %%
# Load one recording you fetched in notebook 00, using the toolkit. (If you're in Colab this
# notebook has its own fresh machine, so there's nothing from notebook 00 lying around —
# `prepare.raw()` fetches the recordings for you. On your own laptop it's already there, and
# this is a no-op.)
stem = prepare.raw()
recording_id = prepare.recording_id(stem)                    # uxssd/01M/BL1/002A -> uxssd_01M_BL1_002A
params = parse_parameter_file(stem.with_suffix(".param")).iloc[0].to_dict()
flat = read_ultrasound_file(stem.with_suffix(".ult"))
n_scanlines, n_depth = int(params["NumVectors"]), int(params["PixPerVector"])
raw = flat[: (flat.size // (n_scanlines * n_depth)) * n_scanlines * n_depth].reshape(-1, n_scanlines, n_depth)
print(f"{recording_id}: {raw.shape[0]} raw frames of {raw.shape[1]}×{raw.shape[2]}")

# %% [markdown]
# ### The raw frame looks wrong
# Here's a single raw frame plotted as-is: 63 scanlines stacked side-by-side, 412 deep. You
# can sort of make out structure, but the proportions are all wrong — the beams haven't been
# fanned out into their real positions yet.

# %%
frame_idx = len(raw) // 2
fig, ax = plt.subplots(figsize=(3, 5))
ax.imshow(raw[frame_idx].T, cmap="gray", aspect="auto")
ax.set(title="raw .ult frame (polar)", xlabel="scanline (beam)", ylabel="depth")
plt.show()

# %% [markdown]
# ### Fan the beams out with the toolkit
# We hand `transform_ultrasound` the raw frame plus the probe geometry from the `.param`
# file. It returns the image with the probe at the *top*; to view it the way clinicians do
# (tongue pointing up) we just rotate 90° counter-clockwise.
#
# > 🤓 *The math, if you're curious (optional).* A stored sample at (scanline $i$, depth
# > $j$) sits at angle $\varphi = (i-31)\,\Delta\theta$ from straight-down and distance
# > $\rho = (j+\text{offset})/\text{ppm}$ from the probe, so it lives at
# > $x=\rho\sin\varphi,\ y=\rho\cos\varphi$. `transform_ultrasound` inverts that for every
# > output pixel — you don't have to.

# %%
def fan(frames):
    """Fan the raw scanlines out into a real image, then rotate so the tongue points up.
    (frames: ``(..., 63, 412)`` -> ``(T, H, W)``).

    `pixels_per_mm=2` is the resolution the pose model (notebook 02) was tuned for — it's the
    value the original project uses. (Use 1 and the image comes out twice as big, which throws
    the model off.)
    """
    cart = transform_ultrasound(
        frames, num_scanlines=n_scanlines, size_scanline=n_depth,
        angle=float(params["Angle"]), zero_offset=int(params["ZeroOffset"]), pixels_per_mm=2,
    )
    return np.rot90(cart, 1, axes=(1, 2)).astype(np.uint8)

tongue_up = fan(raw[frame_idx])[0]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].imshow(raw[frame_idx].T, cmap="gray", aspect="auto"); axes[0].set_title("raw (polar)")
axes[1].imshow(tongue_up, cmap="gray"); axes[1].set_title(f"fanned out (Cartesian) {tongue_up.shape}")
for a in axes: a.axis("off")
plt.show()

# %% [markdown]
# 🎉 That bright curved band is the surface of the tongue; the dark notch at the
# bottom-center is the probe under the chin. Now let's fan out **the whole recording** and save
# it — notebook 02 will run the tongue tracker over every frame. (This takes ~30 seconds; it's
# the slow, one-time step of turning a raw recording into something we can analyze.)

# %%
# fan out in chunks so we can show a progress bar (it's the slow step)
frames = np.concatenate([fan(raw[i:i + 200]) for i in tqdm(range(0, len(raw), 200), desc="fanning out")])
print(f"fanned out the whole recording: {frames.shape}")

paths.FRAMES.mkdir(parents=True, exist_ok=True)
np.savez(paths.FRAMES / f"{recording_id}.npz", frames=frames, fps=float(params["FramesPerSec"]))
out = viz.render_video(frames, None, paths.FRAMES / f"{recording_id}_raw.mp4", fps=24)
print("wrote", out)

fig, ax = plt.subplots(figsize=(5, 3)); ax.imshow(frames[len(frames)//2], cmap="gray")
ax.set_title("one fanned-out frame — the tongue is the bright arch"); ax.axis("off"); plt.show()
