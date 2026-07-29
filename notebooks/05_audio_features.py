# %% [markdown]
# # 05 · The audio side
#
# PULSE doesn't only watch the tongue — it also *listens*. A speech-language pathologist
# scores by ear, so the audio carries a lot of signal. We compute the standard hand-crafted
# acoustic features:
#
# - **MFCCs** — a compact summary of the sound's spectral "shape" (13 numbers per frame,
#   plus how they change over time).
# - **spectral** features — brightness (centroid), noisiness (flatness), etc.
# - **formants F1/F2/F3** — the resonant frequencies that distinguish vowels and some
#   consonants.
#
# Crucially, audio alone sometimes *misses* a correct production: a child can put their
# tongue in the right place but still sound a bit off (a "covert contrast"). That's exactly
# the gap the tongue features fill in notebook 06.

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
import librosa
import matplotlib.pyplot as plt

from pulse import paths, audio, prepare, viz
viz.setup_style()

# Use a recording you fetched in notebook 00 — `prepare.raw()` fetches it if it isn't here
# yet, which is the case in Colab (this notebook gets its own fresh machine).
wav = prepare.raw().with_suffix(".wav")
y, sr = librosa.load(wav, sr=audio.SAMPLE_RATE)
print(f"{wav.name}: {len(y)/sr:.1f}s of audio at {sr} Hz")

# %% [markdown]
# ### The spectrogram — sound as a picture
# Time runs left→right, frequency bottom→top, brightness = energy. You can see the
# separate words as bursts of energy.

# %%
S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=audio.N_FFT, hop_length=audio.HOP_LENGTH)
fig, ax = plt.subplots(figsize=(11, 3))
img = librosa.display.specshow(librosa.power_to_db(S, ref=np.max), sr=sr,
                               hop_length=audio.HOP_LENGTH, x_axis="time", y_axis="mel", ax=ax)
ax.set_title("mel spectrogram"); fig.colorbar(img, ax=ax, format="%+2.0f dB")
plt.show()

# %% [markdown]
# ### MFCCs and formants
# The MFCCs (top) are the features the classifier actually uses. The formant tracks
# (bottom) show F1/F2/F3 wandering as the child moves between vowels and consonants.

# %%
mf = audio.mfccs(y, sr)         # (T, 39)
fm = audio.formants(y, sr)      # (T, 3)

fig, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
axes[0].imshow(mf[:, :13].T, aspect="auto", origin="lower", cmap="coolwarm")
axes[0].set(ylabel="MFCC #", title="MFCCs over time")
t = np.arange(len(fm)) * audio.HOP_LENGTH / sr
for k, c in zip(range(3), ["#E74C3C", "#3498DB", "#2ECC71"]):
    axes[1].plot(t[:len(fm)], fm[:, k], ".", ms=2, color=c, label=f"F{k+1}")
axes[1].set(xlabel="time (s)", ylabel="Hz", title="formants"); axes[1].legend()
plt.show()

# %% [markdown]
# ### Binning to line up with the tongue features
# Just like the tongue features, we summarize the audio into 5 time-bins per phoneme so
# the two modalities can be concatenated.
#
# 👉 **Your turn.** Phonemes have different lengths, but the model needs a *fixed-size*
# summary of each one. Fill in `bin_means`: split the frames into `n_bins` equal chunks
# along time and average each chunk. Run it — the `assert` checks the output shape.

# %%
# Pretend this is the audio for one phoneme (a 0.2 s slice).
clip = audio.all_features(y, sr)[100:120]     # (~20 frames, 48 features)
n_bins = 5

def bin_means(per_frame, n_bins=5):
    """Summarize a (T, F) clip into (n_bins, F).

    `per_frame` is (T frames, F features). Split the T frames into `n_bins` roughly-equal
    chunks along axis 0 and average each chunk, giving one row per bin.
    Hint: np.array_split(per_frame, n_bins) splits the rows into n_bins pieces; take each
          piece's mean over axis=0, then np.stack the results.
    """
    # BEGIN SOLUTION
    return np.stack([chunk.mean(axis=0) for chunk in np.array_split(per_frame, n_bins)])
    # END SOLUTION

binned = bin_means(clip, n_bins)

# ✅ self-check
assert binned.shape == (n_bins, clip.shape[1]), \
    f"expected shape ({n_bins}, {clip.shape[1]}), got {binned.shape}"
print(f"✓ binned audio features: {binned.shape}  (5 time-bins × 48 features)")

# %% [markdown]
# The committed table `data/features/audio_phoneme_features.parquet` has exactly this —
# binned audio features for every scored phoneme — and notebook 06 fuses it with the
# tongue features. Let's peek at it.

# %%
import pandas as pd
at = pd.read_parquet(paths.FEATURES / "audio_phoneme_features.parquet")
print(f"committed audio table: {at.shape[0]} phonemes × {at.shape[1]} columns")
print("e.g. columns:", [c for c in at.columns if "F2" in c][:4])
print("\nNext: notebook 06 — putting tongue + audio together.")
