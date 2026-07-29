"""Where everything lives.

The golden rule of this repo: **no absolute paths anywhere except here**, and even
here we only compute paths *relative to the repo root*. That way the whole thing
works after a plain ``git clone`` on any laptop — no ``/mnt/...`` surprises.

Every other module and notebook imports paths from here instead of hard-coding them.
"""
from __future__ import annotations

from pathlib import Path


def _find_repo_root() -> Path:
    """Walk up from this file until we find the repo root (it has ``pyproject.toml``)."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists() and (parent / "data").exists():
            return parent
    # Fallback: two levels up (pulse/pulse/paths.py -> repo root).
    return here.parent.parent


REPO_ROOT = _find_repo_root()

DATA = REPO_ROOT / "data"
RAW = DATA / "raw"                 # fetched UltraSuite (gitignored)
FRAMES = DATA / "frames"           # Cartesian frames you regenerate in nb 01 (gitignored)
POSES = DATA / "poses"             # committed pixel-space tongue poses (.npz)
FEATURES = DATA / "features"       # committed v1 feature tables (.parquet)
RESULTS = DATA / "results"         # committed v1 reference results (.csv) to check against
LDI_CACHE = DATA / "ldi_cache"     # committed pixel keypoint clouds for the LDI figure (.pkl)
SCORES = DATA / "scores"           # committed SLP pronunciation scores (.csv)
LABELS = DATA / "labels"           # committed phoneme/word .lab files for the sample recordings
WEIGHTS = DATA / "weights"         # the ONNX tongue-pose model (git-LFS)

POSE_WEIGHT = WEIGHTS / "tongue_resnet50.onnx"

NOTEBOOKS = REPO_ROOT / "notebooks"

TOOLS = REPO_ROOT / ".tools"       # auto-provisioned helper binaries, e.g. rsync on Windows (gitignored)


def show() -> None:
    """Print where things resolve to — handy first-cell sanity check in a notebook."""
    print(f"repo root : {REPO_ROOT}")
    for name in ("RAW", "FRAMES", "POSES", "FEATURES", "RESULTS", "LDI_CACHE", "SCORES", "LABELS", "WEIGHTS"):
        p = globals()[name]
        flag = "✓" if p.exists() else "·"
        n = len(list(p.glob("*"))) if p.exists() else 0
        print(f"  {flag} {name:9s} {p}  ({n} items)")
