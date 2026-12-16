"""Dataset, split, missingness and metric helpers for Door 08 (TabPFN-4 Thinking)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent
DATASET_PATH = REPO_ROOT / "shared" / "datasets" / "door08_tabpfn4_thinking.parquet"
DATASET_REL = "shared/datasets/door08_tabpfn4_thinking.parquet"

META_COLUMNS = ("context", "symbol", "horizon", "row_order", "target", "split")
HORIZONS = ("0dte", "short_swing", "swing")  # canonical keys, ordered noisy -> calm
HORIZON_MAP = {"0dte": "0dte", "swing": "swing", "swing_short": "short_swing"}
HORIZON_DISPLAY = {
    "0dte": "0dte (noisy intraday)",
    "short_swing": "short_swing (medium vol)",
    "swing": "swing (calm trend)",
}
SEED = 42
EPS = 1e-6


def feature_columns(frame: pd.DataFrame) -> List[str]:
    """Return the 26 model feature columns in dataset order."""
    return [c for c in frame.columns if c not in META_COLUMNS and c not in ("horizon_key",)]


def load_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load the shared Door 08 parquet with a canonical ``horizon_key`` column."""
    frame = pd.read_parquet(path)
    frame = frame.copy()
    frame["horizon_key"] = frame["horizon"].map(HORIZON_MAP)
    if frame["horizon_key"].isna().any():
        bad = sorted(frame.loc[frame["horizon_key"].isna(), "horizon"].unique().tolist())
        raise ValueError("Unknown horizon values in dataset: %s" % bad)
    return frame


def split_frames(frame: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Official chronological 70/15/15 split: train, validation, test."""
    splits = {}
    for name in ("train", "validation", "test"):
        part = frame[frame["split"] == name].reset_index(drop=True)
        if part.empty:
            raise ValueError("Official split %r is empty" % name)
        splits[name] = part
    return splits["train"], splits["validation"], splits["test"]


def structural_all_nan_features(reference: pd.DataFrame, features: Iterable[str]) -> List[str]:
    """Columns that are 100% missing across the full reference dataset (contract-level NaN)."""
    return [c for c in features if bool(reference[c].isna().all())]


def active_missingness_features(reference: pd.DataFrame, features: Iterable[str]) -> List[str]:
    """Columns observed at least once in the reference dataset (effective missingness basis)."""
    return [c for c in features if not bool(reference[c].isna().all())]


def effective_missingness(frame: pd.DataFrame, active_features: Iterable[str]) -> np.ndarray:
    """Per-row missingness rate over the training-active (non-constant) feature columns.

    The 12 structurally all-NaN option-surface columns are excluded because they are
    missing by contract on every row (raw missingness is ~50% for every tick and has
    no row-level information); see README for the full rationale.
    """
    cols = list(active_features)
    if not cols:
        return np.zeros(len(frame), dtype=float)
    return frame[cols].isna().mean(axis=1).to_numpy(dtype=float)


def raw_missingness(frame: pd.DataFrame, features: Iterable[str]) -> np.ndarray:
    return frame[list(features)].isna().mean(axis=1).to_numpy(dtype=float)


def brier_skill_score(brier: float, target: np.ndarray, climatology_rate: float) -> float:
    """BSS = 1 - Brier_model / Brier_climatology (climatology = train positive rate)."""
    y = np.asarray(target, dtype=float)
    reference = float(np.mean((y - float(climatology_rate)) ** 2))
    if reference <= 0.0:
        return 0.0
    return float(1.0 - float(brier) / reference)


def classification_metrics(
    probabilities: Iterable[float],
    target: Iterable[int],
    climatology_rate: float,
) -> Dict[str, float]:
    """Binary classification metrics used across all Door 08 tables and charts."""
    y = np.asarray(list(target), dtype=int)
    p = np.asarray(list(probabilities), dtype=float)
    if p.shape != y.shape:
        raise ValueError("probabilities and target length mismatch")
    if len(p) == 0:
        raise ValueError("empty evaluation set")
    clipped = np.clip(p, EPS, 1.0 - EPS)
    brier = float(brier_score_loss(y, p))
    has_two_classes = len(np.unique(y)) == 2
    return {
        "n_rows": int(len(y)),
        "positive_rate": round(float(y.mean()), 6),
        "roc_auc": round(float(roc_auc_score(y, p)) if has_two_classes else float("nan"), 6),
        "pr_auc": round(float(average_precision_score(y, p)) if has_two_classes else float("nan"), 6),
        "brier": round(brier, 6),
        "log_loss": round(float(log_loss(y, clipped, labels=[0, 1])), 6),
        "bss": round(brier_skill_score(brier, y, climatology_rate), 6),
    }


def dataset_summary(
    frame: pd.DataFrame,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    features: List[str],
    climatology_rate: float,
) -> Dict[str, object]:
    """Compact, deterministic dataset metadata for metrics.json and docs."""
    return {
        "path": DATASET_REL,
        "rows": int(len(frame)),
        "features": len(features),
        "contexts": sorted(frame["context"].unique().tolist()),
        "n_contexts": int(frame["context"].nunique()),
        "symbols": sorted(frame["symbol"].unique().tolist()),
        "horizons": list(HORIZONS),
        "raw_horizons": sorted(frame["horizon"].unique().tolist()),
        "splits": {
            name: {
                "rows": int(len(part)),
                "positive_rate": round(float(part["target"].mean()), 6),
                "by_horizon": {
                    key: int((part["horizon_key"] == key).sum()) for key in HORIZONS
                },
            }
            for name, part in (("train", train), ("validation", validation), ("test", test))
        },
        "climatology_train_rate": round(float(climatology_rate), 6),
        "all_nan_features": structural_all_nan_features(frame, features),
        "active_missingness_features": active_missingness_features(frame, features),
    }
