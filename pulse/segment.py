"""Cutting individual phonemes out of a recording (notebook 03).

A recording is a whole spoken prompt ("a red lorry"); we only care about specific
target sounds — /r/, /k/, /g/ — because that's what the clinicians scored. The
forced-aligned ``.lab`` file tells us *when* each phoneme happens (in seconds); we
convert that to frame indices and slice the pose array.

We also split each phoneme into 5 equal **time bins** (0-20%, 20-40%, ..., 80-100%).
Phonemes have different durations, but binning gives every one a fixed-length
description so we can compare and feed them to a classifier.

The target phones and the seconds->frames logic match the paper's pipeline exactly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .io import PhonemeSegment, phoneme_instances, read_lab

TARGET_PHONES = ("r", "k", "g")


def seconds_to_frames(start_s: float, end_s: float, fps: float, n_total: int) -> tuple[int, int]:
    """Convert a (start, end) time window in seconds to clamped frame indices.

    ``int(start_s * fps)`` (truncate, not round), then clamp into ``[0, n_total]`` and
    guarantee at least one frame. (You implement this idea yourself in notebook 03; this
    copy keeps the rest of the library self-contained.)
    """
    sf = max(0, min(int(start_s * fps), n_total - 1))
    ef = max(sf + 1, min(int(end_s * fps), n_total))
    return sf, ef


@dataclass
class Instance:
    """One scored/extracted phoneme token within a recording."""

    recording_id: str
    phone: str
    start_s: float
    end_s: float
    start_frame: int
    end_frame: int
    fps: float

    @property
    def n_frames(self) -> int:
        return self.end_frame - self.start_frame


def bin_boundaries(start_frame: int, end_frame: int, n_bins: int = 5) -> list[tuple[int, int]]:
    """Frame ranges for each of the ``n_bins`` equal-percentage time bins.

    Matches the paper's binning: ``start + int((i/n) * length)``.
    """
    length = end_frame - start_frame
    out = []
    for b in range(n_bins):
        bs = start_frame + int((b / n_bins) * length)
        be = start_frame + int(((b + 1) / n_bins) * length)
        out.append((bs, be))
    return out


def segment_recording(
    recording_id: str,
    lab_path,
    poses: np.ndarray,
    fps: float,
    phones: tuple[str, ...] = TARGET_PHONES,
) -> list[Instance]:
    """Every target-phone token in one recording (label-driven).

    Args:
        recording_id: the recording stem.
        lab_path: path to its ``.lab`` phoneme-label file.
        poses: ``(T, 16, 3)`` poses for the recording (used only for its length).
        fps: frame rate.
        phones: which phonemes to pull out (default /r/, /k/, /g/).
    """
    segments: list[PhonemeSegment] = read_lab(lab_path)
    n_total = len(poses)
    out: list[Instance] = []
    for phone in phones:
        for seg in phoneme_instances(segments, phone):
            sf, ef = seconds_to_frames(seg.start_s, seg.end_s, fps, n_total)
            if ef - sf < 3:        # too short to be meaningful
                continue
            out.append(Instance(recording_id, phone, seg.start_s, seg.end_s, sf, ef, fps))
    return out
