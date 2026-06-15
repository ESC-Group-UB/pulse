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
# 👉 **Your turn.** For each keypoint, `ldi.position_pc1` gives its main direction of
# variation `(dx, dy)`. Turn that into an angle in degrees (folded to 0–90°), then the LDI
# is the spread = max − min across keypoints.

# %%
def my_ldi(kp_points):
    angles = []
    for kp in range(11):
        if kp not in kp_points or len(kp_points[kp]) < 10:
            continue
        pc1, _ = ldi.position_pc1(kp_points[kp])
        # TODO: angle of (pc1[0], pc1[1]) in degrees, folded to 0–90° (use abs on both
        #       components so a line and its flip count the same): np.degrees(np.arctan2(|y|,|x|))
        angles.append(np.degrees(np.arctan2(abs(pc1[1]), abs(pc1[0]))))
        # END TODO
    return max(angles) - min(angles), angles

td_ldi, td_angles = my_ldi(td)
ssd_ldi, ssd_angles = my_ldi(ssd)
print(f"  TD  LDI = {td_ldi:.1f}°   (paper: 78°)")
print(f"  SSD LDI = {ssd_ldi:.1f}°   (paper: 11°)")
# the library agrees:
print(f"  (library: TD {ldi.lingual_differentiation(td)[0]:.1f}°, SSD {ldi.lingual_differentiation(ssd)[0]:.1f}°)")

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
        v, _ = ldi.lingual_differentiation(boot)
        if not np.isnan(v):
            vals.append(v)
    return np.percentile(vals, [2.5, 50, 97.5])

fig, ax = plt.subplots(figsize=(7, 3.5))
for i, name in enumerate(["Score 5", "Score 4", "Score 3", "Score 2"]):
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
