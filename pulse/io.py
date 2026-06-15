"""Reading the forced-aligned phoneme labels (.lab files).

The raw UltraSuite files (`.ult` ultrasound, `.param` geometry, `.wav` audio, `.txt`
prompt) are read with the dataset's own toolkit, **`ustools`** — we don't reinvent that.
The one thing `ustools` doesn't parse is the HTK `.lab` label file, which tells us *which
phoneme happened when* (forced alignment). That's what this little module does.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# HTK label files store times in units of 100 nanoseconds.
HTK_UNITS_PER_SECOND = 10_000_000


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
