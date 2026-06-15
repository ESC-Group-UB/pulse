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
# The library separates the *kinematic* (movement) ultrasound columns from the rest.
#
# 👉 **Your turn.** Selective fusion = the audio columns **plus** the kinematic ultrasound
# columns. A column is kinematic if its name contains one of
# `speed, jerk, path_length, displacement, excursion, normalized_jerk`.

# %%
# TODO: build `kinematic_cols`: the ultrasound columns (us_cols) whose name contains any
#       of the kinematic keywords in classify.KINEMATIC. Then selective = audio + kinematic.
kinematic_cols = [c for c in us_cols if any(k in c for k in classify.KINEMATIC)]
# END TODO

sets = {
    "Ultrasound": us_cols,
    "Audio": audio_cols,
    "Naive fusion": audio_cols + us_cols,
    "Selective fusion": audio_cols + kinematic_cols,
}
print({k: len(v) for k, v in sets.items()})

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
