# %% [markdown]
# # 06 · Scoring with selective fusion — the main result
#
# Now we put it together. The task: given a phoneme's features, predict whether a clinician
# scored it **correct (5)** or **not (1–4)**. The honest test of "does this help a *new*
# child?" is **leave-one-speaker-out (LOSO)**: train on 8 children, test on the 9th, and
# rotate through all 9.
#
# We compare four feature sets and watch what happens:
#
# | feature set | what's in it |
# |---|---|
# | Audio only        | just the sound |
# | Ultrasound only   | just the tongue |
# | Naive fusion      | everything thrown together |
# | **Selective fusion** | audio **+ only the kinematic** tongue features |
#
# The surprise: throwing in *all* the tongue features (naive fusion) makes things **worse**
# than audio alone — because static tongue *shape* mostly encodes *which child* it is (every
# kid's tongue is shaped differently). Keeping only *movement* features fixes it.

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
from sklearn.metrics import roc_curve

from pulse import paths, classify, viz
viz.setup_style()

# Load the committed feature tables (all 1,151 scored phonemes, 9 children).
df, us_cols, audio_cols = classify.load_dataset()
print(f"{len(df)} phonemes · {df.participant.nunique()} children · "
      f"{(df.primary_score==5).sum()} correct, {(df.primary_score<5).sum()} impaired")

# %% [markdown]
# ### Build the four feature sets
# 👉 **Your turn — this is the key idea of the whole paper.** Build **selective fusion**:
# all the audio columns **plus only the *kinematic* (movement)** ultrasound columns. A column
# is kinematic if its name contains one of the keywords in `classify.KINEMATIC`
# (`speed, jerk, path_length, displacement, excursion, normalized_jerk`) — that keeps *how the
# tongue moves* and drops the static *shape/position* features (which mostly encode *which
# child* it is). Fill in `selective_columns`; the `assert`s check you kept the audio and
# dropped the static features.

# %%
print("kinematic keywords:", classify.KINEMATIC)

def selective_columns(us_cols, audio_cols):
    """All audio columns + only the *kinematic* ultrasound columns.

    A column `c` from `us_cols` is kinematic if any keyword in `classify.KINEMATIC` appears
    in its name — i.e. `any(k in c for k in classify.KINEMATIC)`. Return the audio columns
    followed by just those kinematic ultrasound columns.
    """
    # BEGIN SOLUTION
    kinematic = [c for c in us_cols if any(k in c for k in classify.KINEMATIC)]
    return list(audio_cols) + kinematic
    # END SOLUTION

selective = selective_columns(us_cols, audio_cols)

# ✅ self-check
assert set(audio_cols) <= set(selective), "selective fusion must keep ALL the audio columns"
assert not any("tongue_length" in c or "dorsum_x" in c for c in selective), \
    "selective fusion must DROP the static shape/position features"
assert len(audio_cols) < len(selective) < len(audio_cols) + len(us_cols), \
    "you should keep SOME ultrasound columns (the kinematic ones), but not all of them"

sets = {
    "Ultrasound": us_cols,
    "Audio": audio_cols,
    "Naive fusion": audio_cols + us_cols,
    "Selective fusion": selective,
}
print("✓", {k: len(v) for k, v in sets.items()})

# %% [markdown]
# ### Run leave-one-speaker-out (this trains 9×4 = 36 models, ~1–2 min)

# %%
results = classify.evaluate_all(df, sets)
paper = {"Ultrasound": 0.508, "Audio": 0.687, "Naive fusion": 0.661, "Selective fusion": 0.725}
print(f"{'feature set':<18}{'your AUC':>9}{'paper':>8}")
for _, r in results.iterrows():
    print(f"  {r.feature_set:<18}{r.auc:>9.3f}{paper[r.feature_set]:>8.3f}")

# %% [markdown]
# ### The ROC curves
# Higher/more-to-the-left = better. Watch **Naive fusion dip below Audio**, and
# **Selective fusion rise above** it.

# %%
y = (df.primary_score.values == 5).astype(int)
order = ["Ultrasound", "Audio", "Naive fusion", "Selective fusion"]
cols = {"Ultrasound": "#888", "Audio": "#ff7f0e", "Naive fusion": "#d62728", "Selective fusion": "#2ECC71"}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
for name in order:
    r = results[results.feature_set == name].iloc[0]
    fpr, tpr, _ = roc_curve(y, r._proba)
    ax1.plot(fpr, tpr, color=cols[name], lw=2, label=f"{name}  ({r.auc:.3f})")
ax1.plot([0, 1], [0, 1], "--", color="gray", lw=1)
ax1.set(xlabel="false positive rate", ylabel="true positive rate", title="LOSO ROC"); ax1.legend(fontsize=8)

aucs = [results[results.feature_set == n].iloc[0].auc for n in order]
ax2.bar(range(4), aucs, color=[cols[n] for n in order])
ax2.axhline(results[results.feature_set == "Audio"].iloc[0].auc, ls="--", color="#ff7f0e", lw=1)
ax2.set(xticks=range(4), ylim=(0.45, 0.8), ylabel="AUC", title="audio is the line to beat")
ax2.set_xticklabels(["US", "Audio", "Naive", "Selective"], rotation=15)
plt.tight_layout(); plt.show()

# %% [markdown]
# 🎯 **The result.** Selective fusion (audio + tongue *movement*) beats audio alone, while
# naive fusion (audio + *everything*) is worse than audio. The lesson that makes PULSE work:
# **how the tongue moves generalizes across children; what it looks like does not.**
#
# Notebook 07 visualizes *why* the movement differs; notebook 08 finds the specific
# productions that selective fusion rescues.
