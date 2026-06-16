"""Tongue keypoints: names, regions, and loading the poses you compute in notebook 02.

A "pose" is the position of 16 tracked points on the tongue (and nearby anatomy)
in one ultrasound frame. Stacked over time you get the tongue *moving*. The file
format is a tiny ``.npz`` with ``poses`` of shape ``(T, 16, 3)`` — for every frame,
16 keypoints, each ``[x_pixel, y_pixel, confidence]`` — plus the frame rate ``fps``.
Notebook 02 writes these to ``data/poses/`` for the recording you fetched.

All coordinates here are **pixels** in the Cartesian ultrasound image (the same
space the pose model outputs). No millimetres anywhere — see the README.
"""
from __future__ import annotations

import numpy as np

from . import paths

# The 16 keypoints, in order. 0-10 trace the tongue *surface* (back -> tip);
# 11-15 are nearby anatomical landmarks the model also tracks.
KEYPOINT_NAMES = [
    "Vallecula", "Root1", "Root2", "Body1", "Body2",
    "Dorsum1", "Dorsum2", "Blade1", "Blade2", "Tip1", "Tip2",
    "Hyoid", "Mandible", "ShortTendon", "Thyroid1", "Thyroid2",
]
KP_SHORT = ["Val", "Rt1", "Rt2", "Bd1", "Bd2", "Ds1", "Ds2", "Bl1", "Bl2", "Tp1", "Tp2"]

N_CONTOUR = 11                       # the tongue-surface keypoints (0-10)
CONTOUR = list(range(N_CONTOUR))

# Named regions along the tongue (indices into the 16 keypoints).
ROOT = [1, 2]
BODY = [3, 4]
DORSUM = [5, 6]
BLADE = [7, 8]
TIP = [9, 10]


def load_poses(recording_id: str) -> np.ndarray:
    """Load the poses you computed in notebook 02. ``-> (T, 16, 3)`` ``[x, y, conf]``.

    ``recording_id`` is the file stem, e.g. ``"uxssd_01M_BL1_002A"``. These are written to
    ``data/poses/`` by notebook 02 — run it first.
    """
    npz = paths.POSES / f"{recording_id}.npz"
    if not npz.exists():
        raise FileNotFoundError(
            f"No poses for {recording_id!r} at {npz}. Run notebook 02 first to compute them. "
            f"Available: {[p.stem for p in sorted(paths.POSES.glob('*.npz'))][:8]}"
        )
    return np.load(npz)["poses"]


def pose_fps(recording_id: str) -> float:
    """Frame rate (Hz) stored alongside the poses."""
    return float(np.load(paths.POSES / f"{recording_id}.npz")["fps"])


def available_recordings() -> list[str]:
    """Recording ids you've computed poses for (written by notebook 02)."""
    return sorted(p.stem for p in paths.POSES.glob("*.npz"))


def turbo_color(kp_idx: int, lo: float = 0.1, hi: float = 0.9):
    """A stable per-keypoint color from the 'turbo' colormap (RGBA in 0-1).

    Keypoint 0 (vallecula, back) is blue-ish; keypoint 10 (tip, front) is red-ish.
    Used everywhere so the same keypoint is always the same color.
    """
    import matplotlib.pyplot as plt

    return plt.colormaps["turbo"](lo + kp_idx / 10 * (hi - lo))
