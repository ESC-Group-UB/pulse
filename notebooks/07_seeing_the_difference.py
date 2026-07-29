# %% [markdown]
# # 07 · Seeing the difference
#
# Notebook 06 showed that tongue *movement* helps score speech. This notebook makes that
# visible with two pictures, computed from the pooled cloud of keypoint positions across
# many /r/ productions.
#
# **Lingual Differentiation Index (LDI).** For each tongue keypoint, find the main
# direction it varies in. A typical /r/ needs different regions to do different things, so
# those directions *fan out* across many angles. A disordered /r/ tends to move as a rigid
# block — all directions point the same way. LDI = the angular *spread* (in degrees).
#
# > Because LDI is an *angle*, it doesn't depend on pixels-vs-millimetres — these pixel
# > clouds give the published numbers directly: **TD ≈ 78°, SSD ≈ 11°**.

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
import pickle
import numpy as np
import matplotlib.pyplot as plt

from pulse import paths, ldi, poses, viz
viz.setup_style()

def as_kp(obj):
    """Coerce the cached cloud into {keypoint: (N,2)}."""
    if isinstance(obj, dict):
        return {int(k): np.asarray(v)[:, :2] for k, v in obj.items() if len(np.asarray(v))}
    return {i: np.asarray(v)[:, :2] for i, v in enumerate(obj) if len(np.asarray(v))}

td = as_kp(pickle.load(open(paths.LDI_CACHE / "uxtd_kp_points.pkl", "rb")))
ssd = as_kp(pickle.load(open(paths.LDI_CACHE / "uxssd_kp_points.pkl", "rb")))
print("typically-developing keypoints:", {k: v.shape for k, v in list(td.items())[:3]}, "...")

# %% [markdown]
# ### Compute the LDI
# 👉 **Your turn.** Each tongue keypoint wobbles around as the child says /r/ many times.
# `ldi.position_pc1(points)` finds the **main direction** that cloud of points spreads in,
# and hands it back as a little arrow `(dx, dy)`. The *angle* of that arrow is
# `np.degrees(np.arctan2(dy, dx))`; we `abs()` both parts so an arrow and its opposite count
# the same (giving 0–90°). The **LDI** is just how spread out those 11 angles are:
# `max(angles) − min(angles)`. Fill it in — the `assert`s check you reproduced TD≈78°, SSD≈11°.

# %%
def lingual_differentiation(kp_points):
    """How much the 11 keypoints' motion directions fan out, in degrees.

    `kp_points` is {keypoint_index: (N, 2) positions}. For each keypoint 0..10 that has at
    least 10 points:
      1. main direction:  pc1, _ = ldi.position_pc1(points)     # pc1 is an (dx, dy) arrow
      2. its angle 0–90°: np.degrees(np.arctan2(abs(pc1[1]), abs(pc1[0])))
    Collect those angles in a list; the LDI is max(angles) - min(angles).
    Return (ldi_degrees, angles). If fewer than 3 keypoints qualify, return (float("nan"), []).
    """
    # BEGIN SOLUTION
    angles = []
    for kp in range(11):
        pts = kp_points.get(kp)
        if pts is None or len(pts) < 10:
            continue
        pc1, _ = ldi.position_pc1(pts)
        angles.append(np.degrees(np.arctan2(abs(pc1[1]), abs(pc1[0]))))
    if len(angles) < 3:
        return float("nan"), []
    return float(max(angles) - min(angles)), angles
    # END SOLUTION

td_ldi, td_angles = lingual_differentiation(td)
ssd_ldi, ssd_angles = lingual_differentiation(ssd)
print(f"  TD  LDI = {td_ldi:.1f}°   (paper: 78°)")
print(f"  SSD LDI = {ssd_ldi:.1f}°   (paper: 11°)")

# ✅ self-check
assert 0 <= td_ldi <= 90 and 0 <= ssd_ldi <= 90, "an angle spread should be between 0 and 90°"
assert td_ldi > ssd_ldi, "typical /r/ should be MORE differentiated (bigger LDI) than disordered /r/"
assert td_ldi > 60 and ssd_ldi < 30, f"expected roughly TD≈78°, SSD≈11° — you got {td_ldi:.0f}°, {ssd_ldi:.0f}°"

# %% [markdown]
# ### Picture it: per-keypoint variation directions
# Each arrow is a keypoint's main direction of movement. TD: the arrows point every which
# way (differentiated). SSD: they're nearly parallel (rigid).

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, cloud, name, val in [(axes[0], td, "TD", td_ldi), (axes[1], ssd, "SSD", ssd_ldi)]:
    for kp in range(11):
        if kp not in cloud or len(cloud[kp]) < 10:
            continue
        c = cloud[kp]; m = c.mean(0); pc1, _ = ldi.position_pc1(c)
        scale = c.std() * 1.5
        col = poses.turbo_color(kp)
        ax.scatter(c[:, 0], -c[:, 1], s=2, alpha=0.15, color=col)
        ax.annotate("", xy=(m[0] + pc1[0]*scale, -(m[1] + pc1[1]*scale)),
                    xytext=(m[0] - pc1[0]*scale, -(m[1] - pc1[1]*scale)),
                    arrowprops=dict(arrowstyle="-", color=col, lw=2))
    ax.set_aspect("equal"); ax.set_title(f"{name}: LDI = {val:.0f}°"); ax.axis("off")
plt.show()

# %% [markdown]
# ### A reality check (this is real science!)
# The original paper also reported a *per-score* trend (LDI dropping smoothly 61→38→12→8
# as scores worsen). That looks compelling — but is it solid, or could it be noise? With
# only ~6–8 children per score, we should put **error bars** on it before believing it.
#
# Let's bootstrap: resample the keypoints many times and see how much each score's LDI
# wobbles.

# %%
scores = pickle.load(open(paths.LDI_CACHE / "score_group_kp_points.pkl", "rb"))
rng = np.random.default_rng(0)

def bootstrap_ldi(cloud, n=300):
    vals = []
    for _ in range(n):
        boot = {kp: pts[rng.integers(0, len(pts), len(pts))] for kp, pts in cloud.items() if len(pts) >= 10}
        v, _ = lingual_differentiation(boot)
        if not np.isnan(v):
            vals.append(v)
    return np.percentile(vals, [2.5, 50, 97.5])

from tqdm.auto import tqdm
fig, ax = plt.subplots(figsize=(7, 3.5))
for i, name in enumerate(tqdm(["Score 5", "Score 4", "Score 3", "Score 2"], desc="bootstrapping")):
    if name not in scores:
        continue
    lo, mid, hi = bootstrap_ldi(as_kp(scores[name]))
    ax.errorbar(i, mid, yerr=[[mid - lo], [hi - mid]], fmt="o", capsize=5, color=viz.SCORE_COLORS[5 - i])
ax.set(xticks=range(4), xticklabels=["5", "4", "3", "2"], xlabel="clinician score",
       ylabel="LDI (°)", title="per-score LDI with 95% bootstrap CIs")
plt.show()

print("Notice how much the error bars overlap. The smooth 61/38/12/8 trend the paper")
print("reported is NOT statistically resolvable with this few children — a great example")
print("of 'looks like a pattern, but check the error bars first.' The headline TD≫SSD")
print("contrast (78° vs 11°), though, is rock solid.")
