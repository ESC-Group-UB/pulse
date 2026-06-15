# %% [markdown]
# # 00 · Setup & fetching the data
#
# Welcome! Over the next nine notebooks you'll rebuild **PULSE** — a system that
# watches a child's tongue with ultrasound and helps decide whether they said a
# sound correctly. By the end you'll have reproduced the key result of a research
# paper, one small piece at a time.
#
# This first notebook is about *getting the data and checking your setup*. No heavy
# lifting yet — just look around.
#
# ### What is UltraSuite?
# UltraSuite is a public dataset of children doing speech therapy. For each thing a
# child said ("an *utterance*") it stores a little bundle of files:
#
# | file | what it is |
# |------|------------|
# | `.ult`   | the **ultrasound** — a stack of raw tongue "fan" images |
# | `.param` | settings for that recording (frame rate, image geometry) |
# | `.wav`   | the **audio** from the microphone |
# | `.txt`   | the **prompt** the child was asked to say |
# | `.lab`   | **labels**: which phoneme happened when (we use these in nb 03) |
#
# The full dataset is ~380 GB, so we'll only ever grab a handful of recordings.

# %%
import numpy as np
import matplotlib.pyplot as plt

import pulse
from pulse import paths, io, fetch, viz, exercises

viz.setup_style()

# Where does everything live? (✓ = found, · = missing)
paths.show()

# %% [markdown]
# Above you should see ✓ next to `FEATURES`, `POSES`, `WEIGHTS`, etc. — those are the
# precomputed bits we ship so you don't have to process all 380 GB. `RAW` and `FRAMES`
# are empty because *you* fill them: `RAW` with the recordings you fetch right now.
#
# ### Fetch a couple of recordings
# UltraSuite is distributed over **rsync** (a file-copying tool) with no sign-up. We'll
# pull two recordings for one speaker into `data/raw/`. This needs an internet
# connection; if you're offline it'll just skip.

# %%
SPEAKER = "01M"
RECORDINGS = ["BL1-002A", "BL1-004A"]   # two recordings we also have poses for

try:
    fetch.fetch_speaker("uxssd", SPEAKER, recordings=RECORDINGS)
    print("\nFetched OK.")
except Exception as e:
    print(f"\n(Could not fetch — {e}\n Continuing with what's already in data/raw/.)")

n_ult = sum(1 for _ in paths.RAW.rglob("*.ult"))
print(f"\n{n_ult} ultrasound recording(s) now under data/raw/")
# (The forced-aligned phoneme labels for the sample recordings are already committed
#  under data/labels/ — you only need fetch.fetch_labels() for brand-new recordings.)

# %% [markdown]
# ### Look inside one recording
# Let's open the bundle for one utterance and see that there's nothing magic here.
# First the **prompt** (what the child was asked to say) and the **audio**.

# %%
# Find a fetched recording's files (fall back to a friendly message if none).
ult_files = sorted(paths.RAW.rglob("*.ult"))
if not ult_files:
    raise SystemExit("No .ult files found — run the fetch cell above with a network connection.")

stem = ult_files[0].with_suffix("")          # path without extension
print("Looking at:", stem.name)

prompt = io.read_prompt(stem.with_suffix(".txt"))
sr, audio = io.read_wav(stem.with_suffix(".wav"))
print(f'Prompt: "{prompt}"      audio: {len(audio)/sr:.1f}s at {sr} Hz')

fig, ax = plt.subplots(figsize=(9, 2))
ax.plot(np.arange(len(audio)) / sr, audio, lw=0.4)
ax.set(title=f'"{prompt}"', xlabel="time (s)", ylabel="amplitude")
plt.show()

# %% [markdown]
# ### The `.param` file describes the ultrasound geometry
# The raw `.ult` file is *just bytes* — to make sense of it we need the `.param` file,
# which tells us how the bytes are laid out: how many **scanlines** per frame and how
# many depth samples per scanline. (A *scanline* is one ultrasound beam; *depth* is how
# many echo samples we record along it. Notebook 01 has the full picture — for now just
# know one frame is `NumVectors` scanlines × `PixPerVector` depths.)
#
# 👉 **Your turn.** Open `pulse/exercises.py` and implement **`count_frames`** — how many
# ultrasound frames are in the `.ult` file. Each frame is `NumVectors × PixPerVector` bytes.
# Then re-run this cell.

# %%
param = io.read_param(stem.with_suffix(".param"))
print("param keys:", {k: param[k] for k in ["NumVectors", "PixPerVector", "FramesPerSec"]})

raw_bytes = np.fromfile(stem.with_suffix(".ult"), dtype=np.uint8)
n_scanlines = int(param["NumVectors"])
n_depth = int(param["PixPerVector"])

n_frames = exercises.count_frames(raw_bytes, n_scanlines, n_depth)   # ← you implement count_frames

print(f"frame shape: {n_scanlines} scanlines × {n_depth} deep")
print(f"number of frames: {n_frames}")
print(f"duration from frames: {n_frames / param['FramesPerSec']:.1f}s "
      f"(should ≈ the audio length above)")

# %% [markdown]
# If the frame-count duration roughly matches the audio length, you read the file
# correctly. In **notebook 01** we'll turn those raw byte-frames into an actual picture
# of the tongue.
#
# ### Finally: check the precomputed data loaded
# The science notebooks (06–08) use precomputed features for all 1,151 scored
# phonemes. Let's confirm they're here.

# %%
import pandas as pd

feats = pd.read_parquet(paths.FEATURES / "phoneme_features.parquet")
print(f"committed feature table: {feats.shape[0]} phonemes × {feats.shape[1]} columns")
print("phones:", feats.phone.value_counts().to_dict())
print("sample poses available for:", len(pulse.poses.available_recordings()), "recordings")
print("\nSetup complete ✓  — on to notebook 01.")
