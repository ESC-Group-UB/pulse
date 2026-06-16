"""Scoring tongue productions, and the selective-fusion result (notebooks 06 & 08).

This is where PULSE's headline claim lives. The task: given a phoneme's features,
decide whether a clinician scored it "correct" (5) or not (1-4). We evaluate with
**leave-one-speaker-out** (LOSO): train on 8 children, test on the 9th, rotate. That
measures whether the model generalizes to a *new* child — the clinically honest test.

The key finding comes from comparing feature sets:
  - audio only            -> AUC 0.687
  - ultrasound only       -> 0.508 (near chance: tongue *anatomy* differs per child)
  - naive fusion (all)    -> 0.661 (worse than audio! static features confound)
  - selective fusion      -> 0.725 (audio + only the KINEMATIC ultrasound features)

i.e. *how the tongue moves* generalizes across speakers; *what it looks like* does not.

These helpers operate on the committed feature tables (the paper's official features).
Ports `scripts/v2/regen_v1_roc_thresholds.py` + the rescue analysis.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import auc, roc_curve
from sklearn.model_selection import LeaveOneGroupOut

from . import paths

# Columns that are metadata, not features.
META = {"uid", "phone", "phone_class", "word", "wordPos", "wordIdx", "primary_score",
        "secondary_score", "participant", "session", "start_s", "end_s",
        "duration_ms", "n_frames", "fps"}
# Substrings that mark a *kinematic* (movement) ultrasound feature.
KINEMATIC = ("speed", "jerk", "path_length", "displacement", "excursion", "normalized_jerk")


def load_dataset() -> tuple[pd.DataFrame, list[str], list[str]]:
    """Load + merge the committed feature tables. ``-> (df, us_cols, audio_cols)``.

    Combines UXSSD + UPX ultrasound features (9 speakers, 1151 phonemes) with the
    matching audio features. UPX (speaker 04M) is coded as participant 9.
    """
    us = pd.read_parquet(paths.FEATURES / "phoneme_features.parquet")
    upx = pd.read_parquet(paths.FEATURES / "upx_phoneme_features.parquet")
    upx = upx.copy()
    upx["participant"] = 9
    us = pd.concat([us, upx], ignore_index=True)
    audio = pd.read_parquet(paths.FEATURES / "audio_phoneme_features.parquet")

    us_cols = [c for c in us.columns if c not in META]
    audio_cols = [c for c in audio.columns if c.startswith("audio_bin")]
    df = us.merge(audio[["uid", "phone", "start_s", "end_s"] + audio_cols],
                  on=["uid", "phone", "start_s", "end_s"], how="left")
    # Drop audio columns that are entirely missing after the merge.
    audio_cols = [c for c in audio_cols if not np.all(np.isnan(df[c].values))]
    return df, us_cols, audio_cols


def feature_sets(df: pd.DataFrame, us_cols: list[str], audio_cols: list[str]) -> dict[str, list[str]]:
    """The four feature-set definitions compared in the paper."""
    kin = [c for c in us_cols if any(k in c for k in KINEMATIC)]
    return {
        "Ultrasound": us_cols,
        "Audio": audio_cols,
        "Naive fusion": audio_cols + us_cols,
        "Selective fusion": audio_cols + kin,
    }


def loso_proba(df: pd.DataFrame, cols: list[str], random_state: int = 42,
               progress: bool = False, desc: str | None = None) -> np.ndarray:
    """Leave-one-speaker-out predicted P(correct) for every phoneme.

    Median-imputes missing values, then for each held-out speaker trains XGBoost
    (100 trees, depth 6, lr 0.1 — the paper's settings) on the rest. Set
    ``progress=True`` for a tqdm bar over the 9 speakers.
    """
    from xgboost import XGBClassifier

    X = SimpleImputer(strategy="median").fit_transform(df[cols].values)
    y = (df["primary_score"].values == 5).astype(int)
    groups = df["participant"].values
    proba = np.zeros(len(y), dtype=float)
    splits = LeaveOneGroupOut().split(X, y, groups)
    if progress:
        from tqdm.auto import tqdm
        splits = tqdm(splits, total=len(np.unique(groups)), desc=desc or "LOSO",
                      unit="speaker", leave=False)
    for train, test in splits:
        model = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1,
                              random_state=random_state, eval_metric="logloss", device="cpu")
        model.fit(X[train], y[train])
        proba[test] = model.predict_proba(X[test])[:, 1]
    return proba


def youden_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Operating threshold maximizing Youden's J = TPR - FPR (the paper's choice)."""
    fpr, tpr, thr = roc_curve(y_true, proba)
    return float(thr[np.argmax(tpr - fpr)])


def evaluate_all(df: pd.DataFrame, sets: dict[str, list[str]], progress: bool = True) -> pd.DataFrame:
    """Run LOSO for every feature set. Returns a table of AUCs (+ the proba arrays).

    Shows a per-feature-set progress bar by default (this trains 9 × len(sets) models).
    """
    y = (df["primary_score"].values == 5).astype(int)
    rows = []
    for name, cols in sets.items():
        proba = loso_proba(df, cols, progress=progress, desc=name)
        fpr, tpr, _ = roc_curve(y, proba)
        rows.append({"feature_set": name, "auc": auc(fpr, tpr), "n_features": len(cols),
                     "_proba": proba})
    return pd.DataFrame(rows)


def rescued_instances(df: pd.DataFrame, audio_proba: np.ndarray, fusion_proba: np.ndarray) -> pd.DataFrame:
    """The 'covert contrasts': phonemes audio gets WRONG but selective fusion gets RIGHT.

    A correct (score-5) production that audio scores below its threshold but fusion
    scores above its threshold — i.e. the tongue posture is right even though the
    sound is atypical. The paper finds 68 of these (mostly velars /k/, /g/), zero losses.
    """
    y = (df["primary_score"].values == 5).astype(int)
    ta = youden_threshold(y, audio_proba)
    tf = youden_threshold(y, fusion_proba)
    audio_pred = audio_proba >= ta
    fusion_pred = fusion_proba >= tf
    rescued = (y == 1) & (~audio_pred) & (fusion_pred)
    out = df.loc[rescued, ["uid", "phone", "participant"]].copy()
    return out
