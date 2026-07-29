# %% [markdown]
# # 00 · Setup & getting the data
#
# Welcome! This is a hands-on **machine-learning mini-project** built around a real,
# public research dataset. Over nine notebooks you'll reproduce **PULSE** — a system that
# uses ultrasound video of a child's tongue (plus their audio) to help score how well they
# produced a speech sound. By the end you'll have re-derived the headline result of an
# actual research paper.
#
# The shape of a real project like this:
#
# 1. **Notebooks 0–2 — get the data.** Use the public dataset (**UltraSuite**) and the
#    tools that *ship with it* to turn raw ultrasound into tongue "poses". You mostly drive
#    existing tools here — no need to reinvent file readers or signal processing.
# 2. **Notebooks 3–8 — do the science.** This is where *you* write the code: the **feature
#    engineering** (turning tongue movement into numbers) and the **machine learning**
#    (training a model and interpreting it).
#
# ### What is UltraSuite?
# UltraSuite is a public dataset of children in speech therapy. For each utterance it stores
# a bundle of files (`.ult` ultrasound, `.param` settings, `.wav` audio, `.txt` prompt,
# `.lab` phoneme labels) — and it ships a Python toolkit, **`ustools`**, to read them. We use
# that toolkit instead of writing our own readers.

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

# the dataset's own toolkit (vendored in this repo, github.com/UltraSuite/ultrasuite-tools)
from ustools.read_core_files import parse_prompt_file, read_wav_file, read_ultrasound_file, parse_parameter_file

import pulse
from pulse import paths, fetch, viz
viz.setup_style()

# Where does everything live? (✓ = found, · = missing)
paths.show()

# %% [markdown]
# Above you should see ✓ next to `FEATURES`, `POSES`, `WEIGHTS`, etc. — precomputed bits we
# ship so you don't have to process all 380 GB. `RAW` is empty because *you* fetch a couple
# of recordings into it now.
#
# ### Fetch a couple of recordings
# UltraSuite is distributed over **rsync** (no sign-up). We pull two recordings for one
# speaker into `data/raw/`. (Needs an internet connection; if you're offline it just skips.)

# %%
SPEAKER = "01M"
RECORDINGS = ["BL1-002A", "BL1-004A"]   # two recordings we also have poses for
# (`pulse.prepare` mirrors this choice, so notebooks 01–05 can re-fetch on a fresh machine.)

try:
    fetch.fetch_speaker("uxssd", SPEAKER, recordings=RECORDINGS)
    print("\nFetched OK.")
except Exception as e:
    print(f"\n(Could not fetch — {e}\n Continuing with what's already in data/raw/.)")

ult_files = sorted(paths.RAW.rglob("*.ult"))
print(f"\n{len(ult_files)} ultrasound recording(s) under data/raw/")
assert ult_files, "No .ult files — run the fetch cell above with a network connection."
stem = ult_files[0].with_suffix("")   # path to one recording, without extension

# %% [markdown]
# ### Read one recording with the toolkit
# Each recording is a bundle of sibling files. Let's open them with `ustools`. First the
# **prompt** (what the child was asked to say) and the **audio**.

# %%
prompt = parse_prompt_file(stem.with_suffix(".txt"))[0]
sr, audio = read_wav_file(stem.with_suffix(".wav"))
print(f'Prompt: "{prompt}"      audio: {len(audio)/sr:.1f}s at {sr} Hz')

fig, ax = plt.subplots(figsize=(9, 2))
ax.plot(np.arange(len(audio)) / sr, audio, lw=0.4)
ax.set(title=f'"{prompt}"', xlabel="time (s)", ylabel="amplitude")
plt.show()

# %% [markdown]
# Now the **ultrasound** itself. `ustools` reads the `.param` file (recording settings) and
# the `.ult` file (the raw bytes). The `.ult` is one long flat array; we reshape it into
# frames using the geometry from `.param`. (Notebook 01 explains what "scanlines" and
# "depth" mean — for now just note one frame is `NumVectors × PixPerVector`.)

# %%
params = parse_parameter_file(stem.with_suffix(".param")).iloc[0].to_dict()
print("recording settings:", {k: params[k] for k in ["NumVectors", "PixPerVector", "FramesPerSec"]})

flat = read_ultrasound_file(stem.with_suffix(".ult"))            # one long 1-D array of bytes
n_scanlines, n_depth = int(params["NumVectors"]), int(params["PixPerVector"])
n_frames = flat.size // (n_scanlines * n_depth)
frames = flat[: n_frames * n_scanlines * n_depth].reshape(n_frames, n_scanlines, n_depth)

print(f"ultrasound: {frames.shape}  =  {n_frames} frames of {n_scanlines}×{n_depth}")
print(f"that's {n_frames / params['FramesPerSec']:.1f}s of video — matching the {len(audio)/sr:.1f}s of audio ✓")

# %% [markdown]
# ### Check the precomputed data is here
# The science notebooks (06–08) use precomputed features for all 1,151 scored phonemes — so
# you reproduce the paper's exact numbers without re-processing the whole corpus.

# %%
import pandas as pd

feats = pd.read_parquet(paths.FEATURES / "phoneme_features.parquet")
print(f"committed feature table: {feats.shape[0]} phonemes × {feats.shape[1]} columns")
print("phones scored:", feats.phone.value_counts().to_dict())
print("sample poses shipped for:", len(pulse.poses.available_recordings()), "recordings")
print("\nSetup complete ✓  — on to notebook 01, where we turn raw ultrasound into a tongue picture.")
