#!/usr/bin/env python3
"""Dataset loading, embargo, context sampling and regime-proxy helpers for Door 01.

Extracted from ``benchmark_scaling.py``; the main script re-exports every symbol
for backward compatibility.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent
DATASET_REL = "shared/datasets/door01_go_big.parquet"
DATASET_PATH = REPO_ROOT / DATASET_REL
HORIZON_BARS = 15
EMBARGO_MINUTES = 15
HIGH_VOL_QUANTILE = 0.75

FEATURE_COLUMNS: Tuple[str, ...] = (
    "ret_1m",
    "ret_5m",
    "ret_15m",
    "ret_30m",
    "ret_60m",
    "rv_5m",
    "rv_15m",
    "rv_60m",
    "range_pct",
    "close_loc",
    "log_volume",
    "volume_z_60",
    "sma_gap_15",
    "sma_gap_60",
    "vix_level",
    "vix_chg_15m",
    "vix_chg_60m",
    "spx_basis_pct",
    "minute_et",
    "dow",
)


def load_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    missing = [col for col in FEATURE_COLUMNS + ("ts_utc", "target", "split") if col not in frame.columns]
    if missing:
        raise ValueError("Dataset is missing required columns: %s" % ", ".join(missing))
    return frame.sort_values("ts_utc", kind="mergesort").reset_index(drop=True)


def _iso_z(value: pd.Timestamp) -> str:
    return pd.Timestamp(value).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def apply_embargo(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    horizon_bars: int = HORIZON_BARS,
    embargo_minutes: int = EMBARGO_MINUTES,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Drop the final train session and rows within the label horizon of validation."""
    train_sorted = train.sort_values("ts_utc", kind="mergesort").reset_index(drop=True)
    validation_sorted = validation.sort_values("ts_utc", kind="mergesort").reset_index(drop=True)
    if train_sorted.empty or validation_sorted.empty:
        raise ValueError("train and validation splits must be non-empty")
    last_session = train_sorted["ts_utc"].dt.date.max()
    first_val_ts = validation_sorted["ts_utc"].min()
    boundary = first_val_ts - pd.Timedelta(minutes=embargo_minutes)
    keep = (train_sorted["ts_utc"].dt.date < last_session) & (train_sorted["ts_utc"] < boundary)
    eligible = train_sorted.loc[keep].reset_index(drop=True)
    meta = {
        "horizon_bars": int(horizon_bars),
        "embargo_minutes": int(embargo_minutes),
        "last_train_session": str(last_session),
        "first_validation_session": str(validation_sorted["ts_utc"].dt.date.min()),
        "validation_boundary_utc": _iso_z(first_val_ts),
        "embargo_cutoff_utc": _iso_z(boundary),
        "train_rows_total": int(len(train_sorted)),
        "train_rows_dropped": int(len(train_sorted) - len(eligible)),
        "train_rows_eligible": int(len(eligible)),
        "rule": (
            "Drop the final train session before validation and every train row with "
            "ts_utc >= first_validation_ts - %d minutes (= label horizon of %d bars)."
            % (int(embargo_minutes), int(horizon_bars))
        ),
        "sampling": "k most recent eligible train rows in chronological order (no shuffle).",
    }
    return eligible, meta


def sample_context(eligible_train: pd.DataFrame, requested_rows: int) -> pd.DataFrame:
    """Take the k most recent eligible train rows, preserving chronological order."""
    actual = min(int(requested_rows), len(eligible_train))
    if actual <= 0:
        raise ValueError("requested context must be positive")
    return eligible_train.tail(actual).reset_index(drop=True)


def fit_regime_proxy(eligible_train: pd.DataFrame) -> Dict[str, Any]:
    cols = ("vix_level", "rv_60m", "range_pct")
    medians = {col: float(eligible_train[col].median()) for col in cols}
    filled = eligible_train[list(cols)].fillna(medians)
    means = {col: float(filled[col].mean()) for col in cols}
    stds = {col: float(filled[col].std(ddof=0)) or 1.0 for col in cols}
    score = np.zeros(len(eligible_train), dtype=float)
    for col in cols:
        values = eligible_train[col].fillna(medians[col]).to_numpy(dtype=float)
        score += (values - means[col]) / stds[col]
    threshold = float(np.quantile(score, HIGH_VOL_QUANTILE))
    return {
        "name": "high_volatility_stress",
        "description": (
            "High-volatility / gamma-stress regime proxy: top quartile of a train-standardised "
            "composite z-score of vix_level, rv_60m and range_pct; thresholds fitted on eligible "
            "train rows only and applied unchanged to validation/test."
        ),
        "components": list(cols),
        "medians": medians,
        "means": means,
        "stds": stds,
        "quantile": HIGH_VOL_QUANTILE,
        "score_threshold": round(threshold, 6),
        "weights": {col: 1.0 for col in cols},
    }


def regime_stress_score(frame: pd.DataFrame, proxy: Dict[str, Any]) -> np.ndarray:
    score = np.zeros(len(frame), dtype=float)
    for col in proxy["components"]:
        values = frame[col].fillna(proxy["medians"][col]).to_numpy(dtype=float)
        score += (values - proxy["means"][col]) / proxy["stds"][col]
    return score


def high_vol_mask(frame: pd.DataFrame, proxy: Dict[str, Any]) -> np.ndarray:
    return regime_stress_score(frame, proxy) >= float(proxy["score_threshold"])


__all__ = [
    "DOOR_DIR",
    "REPO_ROOT",
    "DATASET_REL",
    "DATASET_PATH",
    "HORIZON_BARS",
    "EMBARGO_MINUTES",
    "HIGH_VOL_QUANTILE",
    "FEATURE_COLUMNS",
    "load_dataset",
    "_iso_z",
    "apply_embargo",
    "sample_context",
    "fit_regime_proxy",
    "regime_stress_score",
    "high_vol_mask",
]
