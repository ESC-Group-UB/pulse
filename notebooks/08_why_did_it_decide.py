# %% [markdown]
# # 08 · Why did it decide that? (capstone)
#
# Two final questions a clinician would ask:
#
# 1. **Which features matter?** We use **SHAP** to see what's driving the selective-fusion
#    model's decisions.
# 2. **Where does the tongue actually help?** We find the **"rescued"** productions — ones
#    audio scores *wrong* but selective fusion gets *right*. These are **covert contrasts**:
#    the child's tongue is in the right place even though the sound is a little off. That's
#    exactly the clinically useful case. The paper finds **68** of them, almost all velars
#    (/k/, /g/), with **zero** productions made worse.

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

from pulse import paths, classify, viz
viz.setup_style()

df, us_cols, audio_cols = classify.load_dataset()
kin = [c for c in us_cols if any(k in c for k in classify.KINEMATIC)]
audio_set = audio_cols
selective_set = audio_cols + kin

# Leave-one-speaker-out probabilities for the two models (~1 min).
print("running LOSO for audio and selective fusion...")
audio_proba = classify.loso_proba(df, audio_set, progress=True, desc="audio")
fusion_proba = classify.loso_proba(df, selective_set, progress=True, desc="selective fusion")

# %% [markdown]
# ### Find the rescued productions
# A "rescue" is a genuinely correct (score-5) production that **audio** scores below its
# operating threshold but **selective fusion** scores above its threshold.
#
# 👉 **Your turn.** Fill in `find_rescued`: a "rescue" is a production the clinician scored
# **correct** that **audio** gets wrong but **fusion** gets right. It's one combined condition
# over the arrays (`is_correct == 1` **and** audio below its threshold **and** fusion at/above
# its threshold). Run it — the `assert`s confirm every rescue really is a correct, audio-missed one.

# %%
y = (df.primary_score.values == 5).astype(int)              # 1 = clinician scored it correct
ta = classify.youden_threshold(y, audio_proba)              # audio model's decision threshold
tf = classify.youden_threshold(y, fusion_proba)             # fusion model's decision threshold

def find_rescued(is_correct, audio_proba, audio_threshold, fusion_proba, fusion_threshold):
    """Boolean mask of rescued productions — all three conditions at once:
        - is_correct == 1                    (the clinician said it was correct)
        - audio_proba < audio_threshold      (audio model says "no")
        - fusion_proba >= fusion_threshold   (fusion model says "yes")
    Combine them with `&` (elementwise AND on numpy arrays) and return the mask.
    """
    # BEGIN SOLUTION
    return (is_correct == 1) & (audio_proba < audio_threshold) & (fusion_proba >= fusion_threshold)
    # END SOLUTION

rescued = find_rescued(y, audio_proba, ta, fusion_proba, tf)

# ✅ self-check
assert rescued.dtype == bool, "find_rescued should return a True/False mask"
assert y[rescued].all(), "every rescued production should actually be correct (y == 1)"
assert (audio_proba[rescued] < ta).all() and (fusion_proba[rescued] >= tf).all(), \
    "a rescue must be one audio scored below its threshold AND fusion scored at/above its threshold"

# "Losses" = the opposite: correct, audio got it, fusion broke it.
lost = (y == 1) & (audio_proba >= ta) & (fusion_proba < tf)
print(f"rescued: {rescued.sum()}   (paper: 68)")
print(f"lost:    {lost.sum()}   (paper: 0)")

by_phone = df.loc[rescued, "phone"].value_counts()
print("\nrescued by phoneme:", by_phone.to_dict(), " (paper: g 38, k 29, r 1)")

fig, ax = plt.subplots(figsize=(5, 3))
ax.bar(by_phone.index, by_phone.values, color=[{"g": "#2ECC71", "k": "#3498DB", "r": "#E74C3C"}.get(p, "#888") for p in by_phone.index])
ax.set(ylabel="# rescued", title=f"{rescued.sum()} covert contrasts — velars dominate")
plt.show()

# %% [markdown]
# ### What is the model looking at? (SHAP)
# We fit one selective-fusion model on all the data and ask SHAP which features push its
# decisions. Audio features carry the primary signal; the **kinematic tongue features add
# the movement information audio can't hear**.

# %%
import shap
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier

X = SimpleImputer(strategy="median").fit_transform(df[selective_set].values)
model = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1,
                      random_state=42, eval_metric="logloss", device="cpu").fit(X, y)
expl = shap.TreeExplainer(model)
sv = expl.shap_values(X)

# Color each feature by modality: orange = audio, teal = ultrasound (tongue).
is_audio = np.array([c.startswith("audio_") for c in selective_set])
mean_abs = np.abs(sv).mean(0)
top = np.argsort(mean_abs)[::-1][:12][::-1]

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.barh(range(len(top)), mean_abs[top],
        color=["#ff7f0e" if is_audio[i] else "#1ABC9C" for i in top])
ax.set_yticks(range(len(top)))
ax.set_yticklabels([selective_set[i].replace("audio_", "").replace("_mean", "") for i in top], fontsize=8)
ax.set(xlabel="mean |SHAP| (impact on score)", title="top features — orange=audio, teal=tongue movement")
plt.show()

print("\n🎉 You've reproduced PULSE end to end:")
print("   raw ultrasound → tongue poses → features → selective fusion (AUC ~0.72)")
print(f"   → LDI (78° vs 11°) → {int(rescued.sum())} rescued covert contrasts (paper: 68).")
print("   Tongue *movement*, fused with audio, finds correct productions the ear misses.")
