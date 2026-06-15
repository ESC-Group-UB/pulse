"""Reading the raw UltraSuite files.

Every recording in UltraSuite is a little bundle of sibling files that share a name:

    07F-001A.ult     the ultrasound — a stack of raw "fan" frames (just bytes)
    07F-001A.param   text key=value metadata (frame rate, geometry, ...)
    07F-001A.wav     the microphone audio
    07F-001A.txt     the prompt the child was asked to say
    07F-001A.lab     forced-aligned phoneme boundaries (when/which sound)

These readers are deliberately tiny — the whole point of nb 00/01 is to *see* that
an ".ult" file is nothing magic, just `n_frames x n_scanlines x n_depth` bytes.

Adapted from the official `ustools.read_core_files` (Aciel Eshky, 2017) and the
ultrasuite-analysis label parser.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile

# HTK label files store times in units of 100 nanoseconds.
HTK_UNITS_PER_SECOND = 10_000_000


# ── .param ────────────────────────────────────────────────────────────────────
def read_param(param_file: str | Path) -> dict[str, float]:
    """Read a ``.param`` file into a plain ``{name: value}`` dict.

    A param file is just lines of ``Name value``::

        NumVectors 63
        PixPerVector 412
        FramesPerSec 121.4868
        Angle 0.038
        ZeroOffset 50
        PixelsPerMm 10.0

    ``NumVectors`` x ``PixPerVector`` is the shape of one ultrasound frame;
    ``FramesPerSec`` is how fast they were recorded (~121 Hz).
    """
    params: dict[str, float] = {}
    with open(param_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "=" not in line:
                continue
            key, _, val = line.partition("=")
            try:
                params[key.strip()] = float(val.strip())
            except ValueError:
                pass
    return params


# ── .ult ──────────────────────────────────────────────────────────────────────
def read_ult(ult_file: str | Path, param: dict[str, float]) -> np.ndarray:
    """Read a ``.ult`` ultrasound file into a ``(n_frames, n_scanlines, n_depth)`` array.

    The file is just raw ``uint8`` bytes with no header — we reshape it using the
    geometry from the ``.param`` file. Each frame is a "fan" of ``NumVectors``
    scanlines, each ``PixPerVector`` samples deep.
    """
    n_vectors = int(param["NumVectors"])
    pix_per_vector = int(param["PixPerVector"])
    raw = np.fromfile(open(ult_file, "rb"), dtype=np.uint8)
    n_frames = raw.size // (n_vectors * pix_per_vector)
    return raw[: n_frames * n_vectors * pix_per_vector].reshape(
        n_frames, n_vectors, pix_per_vector
    )


# ── .wav ──────────────────────────────────────────────────────────────────────
def read_wav(wav_file: str | Path) -> tuple[int, np.ndarray]:
    """Read a ``.wav`` file -> ``(sample_rate, samples)``."""
    sr, samples = wavfile.read(wav_file)
    return sr, samples


# ── .txt (prompt) ──────────────────────────────────────────────────────────────
def read_prompt(prompt_file: str | Path) -> str:
    """Read the first line of the prompt file (what the child was asked to say)."""
    with open(prompt_file, "r", encoding="utf-8", errors="ignore") as f:
        return f.readline().rstrip()


# ── .lab (phoneme labels) ──────────────────────────────────────────────────────
@dataclass(frozen=True)
class PhonemeSegment:
    """One forced-aligned phoneme: which sound, and the time window it covers."""

    phoneme: str
    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    @property
    def mid_s(self) -> float:
        return (self.start_s + self.end_s) / 2


def read_lab(lab_file: str | Path) -> list[PhonemeSegment]:
    """Parse an HTK ``.lab`` file into a list of :class:`PhonemeSegment`.

    Each line is ``start_100ns end_100ns phoneme``; we divide the times by 10,000,000
    to get seconds.
    """
    segments: list[PhonemeSegment] = []
    with open(lab_file, "r") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 3:
                continue
            start_s = int(parts[0]) / HTK_UNITS_PER_SECOND
            end_s = int(parts[1]) / HTK_UNITS_PER_SECOND
            segments.append(PhonemeSegment(parts[2], start_s, end_s))
    return segments


def phoneme_instances(segments: list[PhonemeSegment], phoneme: str) -> list[PhonemeSegment]:
    """All segments matching ``phoneme`` (e.g. every /r/ in the utterance)."""
    return [s for s in segments if s.phoneme == phoneme]
