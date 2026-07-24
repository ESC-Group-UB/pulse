"""Downloading a few UltraSuite recordings (notebook 00).

UltraSuite is distributed over public **rsync** from Edinburgh — no login, no
registration. The whole corpus is ~380 GB, so we only ever pull a handful of
recordings for a couple of speakers. We never redistribute the raw data; the
student fetches it themselves here.

    rsync -av ultrasuite-rsync.inf.ed.ac.uk::ultrasuite/core-uxssd/core/01M  data/raw/

Windows doesn't ship rsync, so if none is on PATH we auto-provision a small portable
copy (cached under ``.tools/rsync/``, checksum-verified) — no install, no admin. On
Linux/macOS we use the system rsync.

Docs: https://ultrasuite.github.io/download/
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

from . import paths

RSYNC_HOST = "ultrasuite-rsync.inf.ed.ac.uk::ultrasuite"

# A self-contained Cygwin rsync for Windows (rsync.exe + all its DLLs, ~6 MB), so a
# student on Windows doesn't have to install anything. We pin a specific GitHub
# release asset and check its SHA-256 before use — release assets are immutable, so
# this URL/hash pair stays valid, and the checksum means we never run a tampered binary.
_RSYNC_WIN_URL = "https://github.com/rn7s2/rsync-win/releases/download/v0.1.3/rsync-win.zip"
_RSYNC_WIN_SHA256 = "71aace2c517f2b2d250ab0b30f9e8c9bbb5d7b234fadcfbfae3719fe503efb9d"


def _provision_rsync_windows() -> str:
    """Download + cache a portable rsync under ``.tools/rsync/``; return its path.

    Idempotent: once the bundle is unpacked we reuse it, so the download happens at
    most once. Nothing is installed system-wide and no admin rights are needed. The
    archive is checksum-verified before it's unpacked or run.
    """
    cache = paths.TOOLS / "rsync"
    exe = cache / "cygwin64" / "rsync.exe"
    if exe.exists():
        return str(exe)

    cache.mkdir(parents=True, exist_ok=True)
    zip_path = cache / "rsync-win.zip"
    print(f"rsync not found on Windows — fetching a portable copy (~6 MB, one time) into {cache} ...")
    try:
        urllib.request.urlretrieve(_RSYNC_WIN_URL, zip_path)
    except OSError as e:
        raise RuntimeError(
            f"Couldn't download rsync ({e}). Check your internet connection, or install rsync "
            "manually (`winget install rsync`) and re-run. Prefer no rsync at all? Browse the "
            "sample data over HTTPS from Edinburgh DataShare: https://hdl.handle.net/10283/3255"
        ) from e

    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    if digest != _RSYNC_WIN_SHA256:
        zip_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Downloaded rsync bundle failed its checksum (got {digest}, expected "
            f"{_RSYNC_WIN_SHA256}). Refusing to run it — try again, or install rsync manually "
            "(`winget install rsync`)."
        )

    with zipfile.ZipFile(zip_path) as z:
        z.extractall(cache)
    zip_path.unlink(missing_ok=True)
    if not exe.exists():
        raise RuntimeError(f"Unpacked the rsync bundle but {exe} is missing — unexpected archive layout.")
    print(f"  portable rsync ready ({exe.relative_to(paths.REPO_ROOT)})")
    return str(exe)


def _rsync_runner() -> list[str]:
    """The command used to invoke rsync, resolved for the current platform.

    Uses a real ``rsync`` if one is on PATH (Linux/macOS, or a proper install on
    Windows). Otherwise, on Windows, downloads and caches a portable copy so the
    fetch just works with no manual setup. On Linux/macOS without rsync it raises
    with an install hint.
    """
    if shutil.which("rsync"):
        return ["rsync"]
    if os.name == "nt":
        return [_provision_rsync_windows()]
    raise RuntimeError("rsync is not installed — `sudo apt install rsync` (or `brew install rsync`).")


def _rsync(src: str, dest: Path, includes: list[str] | None = None) -> None:
    runner = _rsync_runner()
    dest.mkdir(parents=True, exist_ok=True)
    cmd = [*runner, "-av", "--prune-empty-dirs"]
    if includes is not None:
        # Keep directory structure, the named files, drop everything else.
        cmd += ["--include=*/"] + [f"--include={pat}" for pat in includes] + ["--exclude=*"]
    # Destination is "." with cwd=dest. On Windows this sidesteps two rsync traps: a
    # drive-letter path like "C:\raw" is read by rsync as a remote host, and a Cygwin
    # build wants POSIX-style paths anyway. A relative "." needs neither — rsync just
    # writes into its working directory.
    cmd += [src, "."]
    print("$", "rsync", " ".join(cmd[len(runner):]), f"  (in {dest})")
    subprocess.run(cmd, check=True, cwd=dest)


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
