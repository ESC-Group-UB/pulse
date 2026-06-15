"""Drawing tongues: overlays, little videos, and shared plot style.

Visual feedback is the whole point of this repo, so this module is used in almost
every notebook. The two stars are :func:`overlay_poses` (draw keypoints + the tongue
contour on a frame) and :func:`render_video` (stitch frames into an mp4).

Adapted from `ultrasuite_analysis.pose.viz` and `ultrasuite_analysis.viz.style`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .poses import N_CONTOUR, turbo_color

# Score color scheme (SLP 1-5): red = severe, green = correct. Used in nb 06-08.
SCORE_COLORS = {5: "#2ECC71", 4: "#27AE60", 3: "#F1C40F", 2: "#E67E22", 1: "#E74C3C", 0: "#95A5A6"}
TD_COLOR = "#2ECC71"   # typically-developing
SSD_COLOR = "#E74C3C"  # speech-sound-disorder
BIN_NAMES = ["Onset", "Early", "Mid", "Late", "Offset"]


def setup_style() -> None:
    """Clean, consistent matplotlib defaults. Call once at the top of a notebook."""
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 110,
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "image.cmap": "gray",
        "figure.facecolor": "white",
    })


def _turbo_bgr(kp_idx: int) -> tuple[int, int, int]:
    r, g, b, _ = turbo_color(kp_idx)
    return (int(b * 255), int(g * 255), int(r * 255))  # cv2 wants BGR


def overlay_poses(
    frame: np.ndarray,
    poses_frame: np.ndarray,
    *,
    tongue_polyline: bool = True,
    radius: int = 4,
    min_conf: float = 0.5,
    contour_color: tuple[int, int, int] = (0, 255, 0),
    contour_thickness: int = 2,
) -> np.ndarray:
    """Draw the 16 keypoints (+ tongue contour) on one frame. ``-> (H, W, 3)`` RGB.

    Args:
        frame: ``(H, W)`` grayscale or ``(H, W, 3)`` image.
        poses_frame: ``(16, 3)`` ``[x, y, conf]`` in the same pixels as ``frame``.
        tongue_polyline: connect the 11 surface keypoints into the tongue contour.
        min_conf: skip keypoints the model is unsure about (conf below this).
    """
    import cv2

    if frame.ndim == 2:
        vis = cv2.cvtColor(frame.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    else:
        vis = frame.astype(np.uint8).copy()

    if tongue_polyline:
        pts = [(int(round(x)), int(round(y))) for x, y, _ in poses_frame[:N_CONTOUR]]
        if len(pts) >= 2:
            cv2.polylines(vis, [np.array(pts, np.int32).reshape(-1, 1, 2)],
                          isClosed=False, color=contour_color, thickness=contour_thickness)

    for i, (x, y, conf) in enumerate(poses_frame):
        if conf < min_conf:
            continue
        c = (int(round(x)), int(round(y)))
        cv2.circle(vis, c, radius, _turbo_bgr(i) if i < N_CONTOUR else (200, 200, 200), -1)
        cv2.circle(vis, c, radius, (0, 0, 0), 1)

    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)


def render_video(
    frames: np.ndarray,
    poses: np.ndarray | None,
    out_path: str | Path,
    fps: float = 24.0,
    max_frames: int | None = 200,
) -> Path:
    """Write an mp4 of ``frames`` with the pose overlay. Returns the output path.

    Args:
        frames: ``(T, H, W)`` grayscale Cartesian frames.
        poses: ``(T, 16, 3)`` poses to overlay, or ``None`` for raw frames.
        out_path: where to write the ``.mp4``.
        fps: playback frame rate (ultrasound is ~121 Hz; 24 is comfy to watch).
    """
    import imageio.v2 as imageio

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(frames) if max_frames is None else min(max_frames, len(frames))

    def _even(img: np.ndarray) -> np.ndarray:
        # H.264 needs even width/height — pad one black row/col if odd.
        h, w = img.shape[:2]
        return np.pad(img, ((0, h % 2), (0, w % 2), (0, 0)))

    with imageio.get_writer(out_path, fps=fps, macro_block_size=None) as w:
        for i in range(n):
            if poses is not None:
                rgb = overlay_poses(frames[i], poses[i])
            else:
                rgb = np.repeat(frames[i][..., None], 3, axis=-1).astype(np.uint8)
            w.append_data(_even(rgb))
    return out_path
