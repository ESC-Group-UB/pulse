"""Make sure a notebook's inputs are on disk, rebuilding whatever is missing.

Notebooks 01-05 each consume what an earlier notebook produced:

    fetch (00) -> data/raw/*.ult -> fan out (01) -> data/frames/*.npz
                                                 -> pose model (02) -> data/poses/*.npz

Worked through in order on a laptop those artifacts are already there, and everything in
here is a no-op. In Colab they are not: each "Open in Colab" badge boots a **fresh VM**
with its own empty ``/content``, so a notebook can't rely on one you ran earlier — "run
notebook 02 first" is advice a student in Colab cannot follow. So each notebook asks for
the level it needs and we rebuild the chain up to that point.

The poses are the expensive link (a full pass of the model), so the sample recording's are
committed — 247 KB, straight in git. Notebooks 03-04 therefore just load them and need no
network at all. Notebook 02 still runs the model itself, unconditionally: computing the
poses *is* the notebook, and it never consults the shipped copy.

The frames in between aren't committed (137 MB), but re-fanning them out from raw takes a
few seconds, so notebook 02 pays that instead.

Idempotent throughout: every step is keyed on its artifact already existing, so re-running
a cell recomputes nothing.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import paths

# The sample recordings notebook 00 fetches. Notebook 00 also spells these out, as teaching
# content — if you ever change the sample set, change it in both places.
CORPUS = "uxssd"
SPEAKER = "01M"
RECORDINGS = ["BL1-002A", "BL1-004A"]

CHUNK = 200          # frames per fan-out chunk, so the progress bar moves (and RAM stays flat)
PIXELS_PER_MM = 2    # the resolution the pose model was tuned for — see notebook 01


def recording_id(stem: Path) -> str:
    """``data/raw/uxssd/01M/BL1/002A`` -> ``"uxssd_01M_BL1_002A"``, the artifact key."""
    return "_".join(stem.relative_to(paths.RAW).parts)


def raw() -> Path:
    """Ensure a raw recording is under ``data/raw/``. Returns its extension-less stem.

    This is notebook 00's fetch cell, minus the narration.
    """
    found = sorted(paths.RAW.rglob("*.ult"))
    if not found:
        from . import fetch

        print(f"No raw data yet — fetching {CORPUS}/{SPEAKER} {RECORDINGS} (notebook 00's step) ...")
        try:
            fetch.fetch_speaker(CORPUS, SPEAKER, recordings=RECORDINGS)
        except Exception as e:
            raise RuntimeError(
                f"Couldn't fetch the sample recordings ({e}). This notebook needs them, and they "
                "come from the public UltraSuite rsync mirror — check your connection and re-run "
                "this cell. (Notebooks 06-08 run entirely from committed data if you're offline.)"
            ) from e
        found = sorted(paths.RAW.rglob("*.ult"))
        if not found:
            raise RuntimeError(f"Fetch finished but no .ult file landed under {paths.RAW}.")
    return found[0].with_suffix("")


def frames() -> str:
    """Ensure Cartesian frames exist. Returns the recording id.

    Fans the raw scanlines out exactly the way notebook 01 does, if that hasn't been done.
    """
    existing = sorted(paths.FRAMES.glob("*.npz"))
    if existing:
        return existing[0].stem

    from tqdm.auto import tqdm
    from ustools.read_core_files import parse_parameter_file, read_ultrasound_file
    from ustools.transform_ultrasound import transform_ultrasound

    stem = raw()
    rid = recording_id(stem)
    params = parse_parameter_file(stem.with_suffix(".param")).iloc[0].to_dict()
    n_scanlines, n_depth = int(params["NumVectors"]), int(params["PixPerVector"])
    flat = read_ultrasound_file(stem.with_suffix(".ult"))
    n = flat.size // (n_scanlines * n_depth)
    polar = flat[: n * n_scanlines * n_depth].reshape(-1, n_scanlines, n_depth)

    def fan(chunk):
        cart = transform_ultrasound(
            chunk, num_scanlines=n_scanlines, size_scanline=n_depth,
            angle=float(params["Angle"]), zero_offset=int(params["ZeroOffset"]),
            pixels_per_mm=PIXELS_PER_MM,
        )
        return np.rot90(cart, 1, axes=(1, 2)).astype(np.uint8)

    print(f"No frames yet — fanning out {rid} (notebook 01's step) ...")
    cart = np.concatenate([fan(polar[i:i + CHUNK])
                           for i in tqdm(range(0, len(polar), CHUNK), desc="fanning out")])
    paths.FRAMES.mkdir(parents=True, exist_ok=True)
    np.savez(paths.FRAMES / f"{rid}.npz", frames=cart, fps=float(params["FramesPerSec"]))
    return rid


def poses() -> str:
    """Ensure tongue poses exist. Returns the recording id.

    Normally instant: the sample recording's poses ship with the repo. Only if you're
    working on a recording we don't ship (or deleted them) does this run the model over
    the whole recording the way notebook 02 does — a few minutes on a Colab CPU.
    """
    existing = sorted(paths.POSES.glob("*.npz"))
    if existing:
        return existing[0].stem

    from . import dlc

    rid = frames()
    data = np.load(paths.FRAMES / f"{rid}.npz")
    print(f"No poses yet — running the pose model on {rid} (notebook 02's step) ...")
    p = dlc.PoseModel().predict(data["frames"], progress=True)
    paths.POSES.mkdir(parents=True, exist_ok=True)
    np.savez(paths.POSES / f"{rid}.npz", poses=p, fps=float(data["fps"]))
    return rid
