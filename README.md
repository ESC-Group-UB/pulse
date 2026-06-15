# PULSE — pose-based ultrasound speech evaluation (hands-on edition)

A guided, notebook-by-notebook reproduction of the **PULSE** research project: using
ultrasound video of the tongue (plus audio) to help score children's speech-sound
productions. You start from raw ultrasound and end at the paper's headline result —
**selective fusion of tongue movement and audio beats audio alone** at telling a
correct production from a disordered one.

This repo is built as a **summer-project lab manual**, not a black box. Each notebook
explains an idea, asks you to fill in one small piece (`# TODO`), and immediately plots
the result so you can see whether you got it right.

> **You do not need a GPU.** The tongue-tracking model runs on your CPU. You also don't
> need to process all of UltraSuite (it's ~380 GB) — you fetch a few recordings, and the
> precomputed features for the full study are committed in `data/`.

## The 9 notebooks

| # | Notebook | What you'll do |
|---|----------|----------------|
| 00 | `setup_and_fetch`        | See what UltraSuite is; fetch a few recordings over rsync |
| 01 | `ultrasound_to_image`    | Turn the raw ultrasound "fan" into a tongue picture (polar→Cartesian) |
| 02 | `find_the_tongue`        | Run the pose model **on your CPU** to find 16 tongue keypoints |
| 03 | `cut_out_phonemes`       | Slice out /r/, /k/, /g/ using the forced-aligned labels; 5 time-bins |
| 04 | `articulatory_features`  | Turn tongue motion into numbers: speed, jerk, shape, curvature |
| 05 | `audio_features`         | The acoustic side: MFCCs, spectral features, formants |
| 06 | `selective_fusion`       | The main result: LOSO scoring, **AUC 0.687 → 0.725** |
| 07 | `seeing_the_difference`  | LDI & workspace maps: TD ≈ 78° vs SSD ≈ 11° (+ a stats-rigor exercise) |
| 08 | `why_did_it_decide`      | SHAP + the 68 "rescued" covert-contrast productions |

Notebooks are plain `.py` files with `# %%` cell markers — open them in VS Code (or
Jupyter) and "Run Cell". Solutions live on a separate `solutions` branch.

## Setup

**Prerequisites** (install once):
- [`uv`](https://docs.astral.sh/uv/) — manages the Python environment
- `git-lfs` — the 94 MB pose model is stored with Git LFS (`sudo apt install git-lfs`, or `brew install git-lfs`)
- `rsync` — notebook 00 fetches a couple of raw UltraSuite recordings from the public
  Edinburgh mirror over rsync (`sudo apt install rsync`, or `brew install rsync`; preinstalled
  on macOS/most Linux). *Only notebooks 00–02 need it* — the rest run from committed data offline.

```bash
git lfs install            # enable Git LFS
git lfs pull               # download the pose model
uv sync                    # install the Python deps (CPU-only)
```

Then open `notebooks/00_setup_and_fetch.py` and start running cells.

## A note on coordinates (no millimetres)

Everything here is in **pixel** coordinates of the ultrasound image. The original
research also explored a millimetre (fan-rectified) version; we deliberately skip it —
it adds fiddly per-probe geometry and changes none of the ideas. The paper's headline
numbers are the pixel-space numbers.

## What's in `data/`

| Folder | Contents |
|--------|----------|
| `poses/`      | Committed tongue poses for a few sample recordings (pixel `[x,y,conf]`) |
| `features/`   | The paper's precomputed feature tables for all 1,151 scored phonemes |
| `results/`    | Reference result CSVs to check your numbers against |
| `ldi_cache/`  | Pooled keypoint clouds for the LDI figure (notebook 07) |
| `scores/`     | Clinician pronunciation scores (1–5) |
| `weights/`    | `tongue_resnet50.onnx` — the CPU pose model (Git LFS) |
| `raw/`, `frames/` | What you fetch / generate yourself (git-ignored) |

UltraSuite raw data is fetched by you in notebook 00 from the public mirror; we never
redistribute it.
