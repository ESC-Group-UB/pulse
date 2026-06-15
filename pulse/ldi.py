"""Seeing the difference: Lingual Differentiation Index & Workspace Maps (notebook 07).

Two interpretable pictures of *how independently the tongue moves*, computed from
the cloud of keypoint positions across many /r/ productions.

Lingual Differentiation Index (LDI)
    For each tongue keypoint, find the main direction its position varies in (PC1).
    A typical /r/ needs different regions to do different things, so those directions
    *spread out* across a wide range of angles. A disordered /r/ tends to move as a
    rigid block, so all directions point the same way. LDI = the angular spread
    (max − min, in degrees). Paper: TD ≈ 78°, SSD ≈ 11°.

    LDI is an *angle*, so it doesn't care about pixel vs mm — pixel coordinates give
    the published numbers directly.

Lingual Workspace Map (LWM)
    A heatmap of where each keypoint lives, with a convex hull around it. As scores
    drop, the hulls swell and overlap — the tongue loses spatial precision.

Ports `compute_lingual_differentiation` / hull math from `ultrasuite_analysis.viz`.
"""
from __future__ import annotations

import numpy as np


def position_pc1(positions: np.ndarray) -> tuple[np.ndarray, float]:
    """Principal direction (PC1) of a ``(N, 2)`` cloud + fraction of variance it explains."""
    centered = positions - positions.mean(axis=0)
    cov = np.cov(centered.T)
    vals, vecs = np.linalg.eigh(cov)
    pc1 = vecs[:, np.argmax(vals)]
    frac = float(vals.max() / vals.sum()) if vals.sum() > 0 else np.nan
    return pc1, frac


def lingual_differentiation(kp_points: dict[int, np.ndarray], min_obs: int = 10) -> tuple[float, list[float]]:
    """LDI = angular spread of per-keypoint PC1 directions. ``-> (degrees, per_kp_angles)``.

    Args:
        kp_points: ``{kp_index: (N, 2) positions}`` for the 11 surface keypoints.
        min_obs: skip keypoints with fewer than this many observations.
    """
    angles = []
    for kp in range(11):
        pts = kp_points.get(kp)
        if pts is None or len(pts) < min_obs:
            continue
        pc1, _ = position_pc1(pts)
        # PC1 is a line (no preferred sign), so fold into [0, 90] degrees.
        angles.append(np.degrees(np.arctan2(abs(pc1[1]), abs(pc1[0]))))
    if len(angles) < 3:
        return np.nan, []
    return float(max(angles) - min(angles)), angles


def hull_area(points: np.ndarray) -> float:
    """Convex-hull area of a ``(N, 2)`` cloud (0 if degenerate)."""
    from scipy.spatial import ConvexHull

    if len(points) < 3:
        return 0.0
    try:
        return float(ConvexHull(points).volume)  # 'volume' is area in 2-D
    except Exception:
        return 0.0


def collect_keypoint_clouds(instances, load_poses_fn, conf_min: float = 0.5) -> dict[int, np.ndarray]:
    """Pool per-keypoint position clouds across a list of phoneme instances.

    Args:
        instances: objects with ``recording_id``, ``start_frame``, ``end_frame``.
        load_poses_fn: ``recording_id -> (T, 16, 3)`` pose loader.
        conf_min: drop keypoint samples below this confidence.

    Returns:
        ``{kp_index: (N, 2)}`` for the 11 surface keypoints.
    """
    pts: dict[int, list] = {k: [] for k in range(11)}
    cache: dict[str, np.ndarray] = {}
    for inst in instances:
        rid = inst.recording_id
        if rid not in cache:
            cache[rid] = load_poses_fn(rid)
        seg = cache[rid][inst.start_frame : inst.end_frame]
        for kp in range(11):
            sub = seg[:, kp, :]
            sub = sub[sub[:, 2] >= conf_min][:, :2]
            if len(sub):
                pts[kp].append(sub)
    return {kp: (np.concatenate(v, 0) if v else np.empty((0, 2))) for kp, v in pts.items()}
