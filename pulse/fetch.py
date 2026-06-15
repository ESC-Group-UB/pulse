"""Downloading a few UltraSuite recordings (notebook 00).

UltraSuite is distributed over public **rsync** from Edinburgh — no login, no
registration. The whole corpus is ~380 GB, so we only ever pull a handful of
recordings for a couple of speakers. We never redistribute the raw data; the
student fetches it themselves here.

    rsync -av ultrasuite-rsync.inf.ed.ac.uk::ultrasuite/core-uxssd/core/01M  data/raw/

Docs: https://ultrasuite.github.io/download/
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from . import paths

RSYNC_HOST = "ultrasuite-rsync.inf.ed.ac.uk::ultrasuite"


def _rsync(src: str, dest: Path, includes: list[str] | None = None) -> None:
    if shutil.which("rsync") is None:
        raise RuntimeError("rsync is not installed — `sudo apt install rsync` (or `brew install rsync`).")
    dest.mkdir(parents=True, exist_ok=True)
    cmd = ["rsync", "-av", "--prune-empty-dirs"]
    if includes is not None:
        # Keep directory structure, the named files, drop everything else.
        cmd += ["--include=*/"] + [f"--include={pat}" for pat in includes] + ["--exclude=*"]
    cmd += [src, str(dest)]
    print("$", " ".join(cmd))
    subprocess.run(cmd, check=True)


def fetch_speaker(corpus: str, speaker: str, recordings: list[str] | None = None) -> Path:
    """Fetch one speaker's recordings into ``data/raw/<corpus>/``.

    Args:
        corpus: ``"uxtd"``, ``"uxssd"``, or ``"upx"``.
        speaker: e.g. ``"01M"``.
        recordings: list of recording stems to fetch (e.g. ``["BL1-001A"]``); each
            pulls the matching ``.ult/.param/.wav/.txt``. ``None`` fetches the whole
            speaker directory (can be large — prefer naming a few).

    Returns:
        The local directory the speaker's files landed in.
    """
    dest = paths.RAW / corpus
    src = f"{RSYNC_HOST}/core-{corpus}/core/{speaker}"
    includes = None
    if recordings is not None:
        # Recording stems look like "BL1-002A" (uxssd/upx, session-utt) or "001B"
        # (uxtd, no session). On the mirror these are "BL1/002A.*" and "001B.*".
        includes = []
        for stem in recordings:
            rel = stem.replace("-", "/", 1)   # "BL1-002A" -> "BL1/002A"; "001B" stays
            includes += [f"{rel}.{ext}" for ext in ("ult", "param", "wav", "txt")]
    _rsync(src, dest, includes)
    return dest / speaker


def fetch_labels(corpus: str, recordings: list[str]) -> Path:
    """Fetch phone/word ``.lab`` files for specific recordings into ``data/raw/labels/``.

    We pull only the labels we need (the full label tree is ~12k files). ``recordings``
    are stems like ``"BL1-002A"``; on the mirror the label file is
    ``{corpus}/phone_labels/lab/{speaker}-BL1-002A.lab``.

    Note: the sample recordings' labels are already committed under ``data/labels/``, so
    you usually don't need this — it's here for fetching *new* recordings.
    """
    dest = paths.RAW / "labels"
    src = f"{RSYNC_HOST}/labels-uxtd-uxssd-upx/{corpus}"
    includes = [f"{kind}/lab/*{stem}.lab" for stem in recordings for kind in ("phone_labels", "word_labels")]
    _rsync(src, dest, includes)
    return dest / corpus
