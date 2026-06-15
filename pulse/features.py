"""Describing tongue movement with numbers (notebook 04).

This is the heart of PULSE. A classifier can't look at a tongue video — it needs a
fixed list of numbers per phoneme. We compute three families of *interpretable*
features (you can say in words what each one means) from the pose trajectory:

  kinematic  — how the tongue MOVES:   speed, jerk, path length, displacement,
               normalized jerk (smoothness). These are the features that generalize
               across speakers and drive the paper's result.
  spatial    — the tongue's SHAPE/position: length, height, spread, tip-to-dorsum,
               curvature.
  contour    — finer shape: DFT coefficients, MCI (how curved), NINFL (how many bends).

Every feature is computed per frame, then summarized into the 5 time bins from
``segment.py`` (mean + std per bin), plus a few whole-gesture aggregates.

All formulas match the paper's pipeline (`ultrasuite_analysis.features`). Coordinates
are pixels, so e.g. speed is in pixels/second.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

# Keypoint indices (see poses.py): tip = mean(9,10), dorsum = mean(5,6).
CONTOUR = list(range(11))
TIP_KP, DORSUM_KP = 9, 5


# ── geometry helpers ───────────────────────────────────────────────────────────
def surface(poses: np.ndarray) -> np.ndarray:
    """The 11 tongue-surface keypoints as ``(T, 11, 2)`` (drops confidence)."""
    if poses.ndim == 2:
        poses = poses[None]
    return poses[:, CONTOUR, :2]


def tip_xy(poses: np.ndarray) -> np.ndarray:
    return (poses[:, 9, :2] + poses[:, 10, :2]) / 2


def dorsum_xy(poses: np.ndarray) -> np.ndarray:
    return (poses[:, 5, :2] + poses[:, 6, :2]) / 2


# ── kinematics (how the tongue moves) ──────────────────────────────────────────
def speed(poses: np.ndarray, fps: float) -> np.ndarray:
    """Per-frame speed of every keypoint. ``-> (T, 16)`` in pixels/second.

    Speed = magnitude of the position change between frames (a central difference,
    scaled by the frame rate). No smoothing — matches the paper's ``smooth_window=1``.
    """
    xy = poses[:, :, :2]
    vel = np.gradient(xy, 1.0 / fps, axis=0)
    return np.linalg.norm(vel, axis=-1)


def jerk(poses: np.ndarray, fps: float) -> np.ndarray:
    """Per-frame jerk magnitude (3rd derivative of position). ``-> (T, 16)``.

    Jerk measures *un*-smoothness: jerky movement = high jerk.
    """
    xy = poses[:, :, :2]
    dt = 1.0 / fps
    vel = np.gradient(xy, dt, axis=0)
    acc = np.gradient(vel, dt, axis=0)
    jrk = np.gradient(acc, dt, axis=0)
    return np.linalg.norm(jrk, axis=-1)


def path_length(poses: np.ndarray, kp: int) -> float:
    """Total distance keypoint ``kp`` travels over the segment (pixels)."""
    xy = poses[:, kp, :2]
    return float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=-1)))


def displacement(poses: np.ndarray, kp: int) -> float:
    """Straight-line distance from first to last frame for keypoint ``kp`` (pixels)."""
    return float(np.linalg.norm(poses[-1, kp, :2] - poses[0, kp, :2]))


def normalized_jerk(poses: np.ndarray, fps: float, kp: int) -> float:
    """Dimensionless movement-smoothness metric for keypoint ``kp``.

    ``NJ = sqrt( 0.5 * (T^5 / L^2) * integral(||jerk||^2 dt) )`` — a standard motor-
    control measure. Being dimensionless, it does NOT change with pixel scale.
    """
    j = jerk(poses, fps)[:, kp]
    dt = 1.0 / fps
    integrated = np.sum(j ** 2) * dt
    duration = len(poses) / fps
    L = path_length(poses, kp)
    if L <= 0:
        return 0.0
    return float(np.sqrt(0.5 * (duration ** 5 / L ** 2) * integrated))


# ── spatial (shape & position) ─────────────────────────────────────────────────
def tongue_length(poses: np.ndarray) -> np.ndarray:
    """Arc length along the tongue surface, per frame. ``-> (T,)``."""
    s = surface(poses)
    return np.sum(np.linalg.norm(np.diff(s, axis=1), axis=-1), axis=1)


def tongue_height(poses: np.ndarray) -> np.ndarray:
    """Vertical extent of the tongue surface, per frame. ``-> (T,)``."""
    s = surface(poses)
    return s[:, :, 1].max(axis=1) - s[:, :, 1].min(axis=1)


def tongue_spread(poses: np.ndarray) -> np.ndarray:
    """Horizontal extent of the tongue surface, per frame. ``-> (T,)``."""
    s = surface(poses)
    return s[:, :, 0].max(axis=1) - s[:, :, 0].min(axis=1)


def tip_to_dorsum(poses: np.ndarray) -> np.ndarray:
    """Distance between tip and dorsum, per frame ('bunched' vs 'extended'). ``-> (T,)``."""
    return np.linalg.norm(tip_xy(poses) - dorsum_xy(poses), axis=1)


def curvature(poses: np.ndarray, n_samples: int = 100) -> np.ndarray:
    """Mean tongue-surface curvature per frame (gradient method). ``-> (T,)``.

    Resamples the 11 surface points to a smooth curve and measures how sharply it
    bends, averaged along the tongue. Matches the paper's curvature exactly.
    """
    s = surface(poses)
    nf, npts, _ = s.shape
    t_old = np.linspace(0, 1, npts)
    t_new = np.linspace(0, 1, n_samples)
    x = np.stack([np.interp(t_new, t_old, s[i, :, 0]) for i in range(nf)])
    y = np.stack([np.interp(t_new, t_old, s[i, :, 1]) for i in range(nf)])
    dx, dy = np.gradient(x, axis=1), np.gradient(y, axis=1)
    ddx, ddy = np.gradient(dx, axis=1), np.gradient(dy, axis=1)
    num = np.abs(dx * ddy - dy * ddx)
    den = (dx ** 2 + dy ** 2) ** 1.5
    kappa = np.where(den > 1e-10, num / den, 0.0)
    return np.mean(kappa, axis=1)


# ── contour shape (DFT / MCI / NINFL) ──────────────────────────────────────────
def _resample(points: np.ndarray, n: int = 100) -> np.ndarray:
    from scipy.interpolate import splprep, splev

    if len(points) < 4:
        t_old = np.linspace(0, 1, len(points)); t_new = np.linspace(0, 1, n)
        return np.column_stack([np.interp(t_new, t_old, points[:, 0]),
                                np.interp(t_new, t_old, points[:, 1])])
    try:
        tck, _ = splprep([points[:, 0], points[:, 1]], s=0, k=min(3, len(points) - 1))
        x, y = splev(np.linspace(0, 1, n), tck)
        return np.column_stack([x, y])
    except Exception:
        t_old = np.linspace(0, 1, len(points)); t_new = np.linspace(0, 1, n)
        return np.column_stack([np.interp(t_new, t_old, points[:, 0]),
                                np.interp(t_new, t_old, points[:, 1])])


def mci(poses: np.ndarray, n: int = 100) -> np.ndarray:
    """Modified Curvature Index per frame: arc length / chord length. ``-> (T,)``.

    1.0 = perfectly straight tongue; larger = more curved/bunched.
    """
    out = []
    for fr in surface(poses):
        r = _resample(fr, n)
        arc = np.sum(np.linalg.norm(np.diff(r, axis=0), axis=1))
        chord = np.linalg.norm(r[-1] - r[0])
        out.append(arc / chord if chord > 0 else 1.0)
    return np.array(out)


def ninfl(poses: np.ndarray, n: int = 100, cutoff: float = 0.075, thresh: float = 0.002) -> np.ndarray:
    """Number of inflection points per frame (how many bends). ``-> (T,)``.

    Counts sign changes in the (smoothed) curvature along the tongue — Kabakoff
    et al. (2021). More inflections = a more complex / compensatory shape.
    """
    from scipy.signal import butter, filtfilt

    b, a = butter(2, cutoff, btype="low")
    out = []
    for fr in surface(poses):
        r = _resample(fr, n)
        x, y = r[:, 0], r[:, 1]
        dx, dy = np.gradient(x), np.gradient(y)
        ddx, ddy = np.gradient(dx), np.gradient(dy)
        den = (dx ** 2 + dy ** 2) ** 1.5
        kappa = np.divide(dx * ddy - dy * ddx, den, where=den > 1e-10, out=np.zeros_like(den))
        kf = filtfilt(b, a, kappa)
        sign_changes = np.diff(np.sign(kf))
        significant = np.abs(kf[:-1]) > thresh
        out.append(int(np.sum((sign_changes != 0) & significant)))
    return np.array(out, dtype=float)


def dft_coefficients(poses: np.ndarray, n_coeff: int = 8, n: int = 100) -> np.ndarray:
    """First ``n_coeff`` DFT magnitudes of the tongue's vertical profile. ``-> (T, n_coeff)``.

    A compact 'shape fingerprint': low coefficients = overall shape, high = fine detail.
    """
    out = []
    for fr in surface(poses):
        r = _resample(fr, n)
        yc = r[:, 1] - np.mean(r[:, 1])
        coeffs = np.abs(np.fft.fft(yc)[1 : n_coeff + 1])
        length = np.sum(np.linalg.norm(np.diff(r, axis=0), axis=1))
        out.append(coeffs / length if length > 0 else coeffs)
    return np.array(out)


def excursion(poses: np.ndarray, kp_pair: tuple[int, int]) -> np.ndarray:
    """Per-frame distance of a keypoint pair's midpoint from its frame-0 position."""
    pt = (poses[:, kp_pair[0], :2] + poses[:, kp_pair[1], :2]) / 2
    return np.linalg.norm(pt - pt[0], axis=1)


# ── binning + the full per-phoneme feature vector ──────────────────────────────
def bin_segment(per_frame: dict[str, np.ndarray], n_bins: int = 5) -> dict[str, float]:
    """Summarize per-frame feature arrays into ``n_bins`` time bins (mean + std each)."""
    n = len(next(iter(per_frame.values())))
    out: dict[str, float] = {}
    for b in range(n_bins):
        lo = int((b / n_bins) * n)
        hi = int(((b + 1) / n_bins) * n)
        for name, arr in per_frame.items():
            if hi <= lo:
                out[f"bin{b}_{name}_mean"] = np.nan
                out[f"bin{b}_{name}_std"] = np.nan
            else:
                out[f"bin{b}_{name}_mean"] = float(np.nanmean(arr[lo:hi]))
                out[f"bin{b}_{name}_std"] = float(np.nanstd(arr[lo:hi]))
    return out


def per_frame_features(poses: np.ndarray, fps: float) -> dict[str, np.ndarray]:
    """All per-frame features for a phoneme segment (the things that get binned)."""
    sp = speed(poses, fps)
    jk = jerk(poses, fps)
    tp, dp = tip_xy(poses), dorsum_xy(poses)
    f = {
        "tongue_length": tongue_length(poses),
        "tongue_height": tongue_height(poses),
        "tongue_spread": tongue_spread(poses),
        "curvature": curvature(poses),
        "tip_to_dorsum": tip_to_dorsum(poses),
        "tip_x": tp[:, 0], "tip_y": tp[:, 1],
        "dorsum_x": dp[:, 0], "dorsum_y": dp[:, 1],
        "speed_tip": sp[:, 9], "speed_dorsum": sp[:, 5],
        "jerk_tip": jk[:, 9], "jerk_dorsum": jk[:, 5],
        "mci": mci(poses), "ninfl": ninfl(poses),
    }
    dft = dft_coefficients(poses, n_coeff=8)
    for i in range(8):
        f[f"dft_{i+1}"] = dft[:, i]
    return f


def extract_phoneme_features(segment_poses: np.ndarray, fps: float) -> dict | None:
    """The full fixed-length feature vector for one phoneme segment.

    Returns a dict of binned features (``bin{i}_{name}_mean/std``) plus whole-gesture
    aggregates (path length, displacement, normalized jerk, excursion). ``None`` if the
    segment is too short. This matches the schema of the committed feature tables.
    """
    if len(segment_poses) < 3:
        return None
    out = bin_segment(per_frame_features(segment_poses, fps))
    out["n_frames"] = len(segment_poses)
    out["path_length_tip"] = path_length(segment_poses, 9)
    out["path_length_dorsum"] = path_length(segment_poses, 5)
    out["displacement_tip"] = displacement(segment_poses, 9)
    out["displacement_dorsum"] = displacement(segment_poses, 5)
    if len(segment_poses) >= 5:
        out["normalized_jerk_tip"] = normalized_jerk(segment_poses, fps, 9)
        out["normalized_jerk_dorsum"] = normalized_jerk(segment_poses, fps, 5)
    else:
        out["normalized_jerk_tip"] = np.nan
        out["normalized_jerk_dorsum"] = np.nan
    out["tip_excursion"] = float(np.max(excursion(segment_poses, (9, 10))))
    out["dorsum_excursion"] = float(np.max(excursion(segment_poses, (5, 6))))
    return out
