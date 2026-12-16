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


def train_active_features(train: pd.DataFrame, features: Iterable[str]) -> List[str]:
    """Columns with at least one observed value on the official TRAIN split.

    This yields the 13 train-active features used in the Active-13 ablation:
    the 12 structurally all-NaN columns plus ``us10y`` (all-NaN in train, only
    populated late in test) are dropped. No validation/test information is used.
    """
    return [c for c in features if not bool(train[c].isna().all())]


def cluster_keys(frame: pd.DataFrame) -> np.ndarray:
    """Cluster id ``(horizon_key, row_order)`` for overlap-aware bootstrap.

    Within a horizon, ES/SPX/SPY rows share the same ``row_order`` block, so a
    cluster holds the three correlated symbols at one aligned time step. Using
    ``(horizon_key, row_order)`` avoids colliding identical row_order values
    across horizons of different lengths.
    """
    return frame["horizon_key"].astype(str).to_numpy() + ":" + frame["row_order"].astype(str).to_numpy()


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


def cluster_bootstrap_metrics(
    frame: pd.DataFrame,
    probabilities_by_variant: Dict[str, Iterable[float]],
    climatology_rate: float,
    n_boot: int = 1000,
    seed: int = SEED,
    include_by_horizon: bool = True,
) -> Dict[str, object]:
    """Cluster-bootstrap 95% CIs over ``(horizon_key, row_order)`` blocks.

    Resamples whole row_order clusters (the three correlated symbols in one
    horizon/time block) with replacement, keeping overlap/correlation intact.
    Uses only the supplied split and a fixed RNG seed; no wall-clock values.
    """
    y = frame["target"].to_numpy(dtype=int)
    keys = cluster_keys(frame)
    variants = sorted(probabilities_by_variant.keys())
    probs = {
        name: np.asarray(list(values), dtype=float) for name, values in probabilities_by_variant.items()
    }
    for name, values in probs.items():
        if len(values) != len(y):
            raise ValueError("probabilities for %r do not match frame length" % name)

    def _bootstrap_subset(
        sub_y: np.ndarray,
        sub_keys: np.ndarray,
        sub_probs: Dict[str, np.ndarray],
        sub_seed: int,
        compute_auc: bool,
    ):
        unique = sorted(set(sub_keys.tolist()))
        groups = {key: np.flatnonzero(sub_keys == key) for key in unique}
        rng = np.random.default_rng(int(sub_seed))
        metric_names = ("brier", "bss", "roc_auc", "pr_auc", "log_loss") if compute_auc else ("brier", "bss", "log_loss")
        samples = {
            name: {metric: np.empty(n_boot, dtype=float) for metric in metric_names}
            for name in variants
        }
        delta_samples = {
            name: np.empty(n_boot, dtype=float) for name in variants if name != "thinking_off" and "thinking_off" in variants
        }
        for b in range(n_boot):
            chosen = rng.integers(0, len(unique), size=len(unique))
            idx = np.concatenate([groups[unique[j]] for j in chosen])
            yb = sub_y[idx].astype(float)
            reference = float(np.mean((yb - float(climatology_rate)) ** 2))
            two_classes = len(np.unique(yb)) == 2
            briers: Dict[str, float] = {}
            for name in variants:
                pb = np.clip(sub_probs[name][idx], EPS, 1.0 - EPS)
                brier = float(np.mean((yb - pb) ** 2))
                briers[name] = brier
                samples[name]["brier"][b] = brier
                samples[name]["bss"][b] = 1.0 - brier / reference if reference > 0 else 0.0
                samples[name]["log_loss"][b] = float(
                    -np.mean(yb * np.log(pb) + (1.0 - yb) * np.log(1.0 - pb))
                )
                if compute_auc:
                    if two_classes:
                        samples[name]["roc_auc"][b] = float(roc_auc_score(yb, pb))
                        samples[name]["pr_auc"][b] = float(average_precision_score(yb, pb))
                    else:
                        samples[name]["roc_auc"][b] = np.nan
                        samples[name]["pr_auc"][b] = np.nan
            for name in delta_samples:
                delta_samples[name][b] = briers["thinking_off"] - briers[name]
        point = {
            name: classification_metrics(sub_probs[name], sub_y, climatology_rate) for name in variants
        }
        summary: Dict[str, object] = {}
        for name in variants:
            summary[name] = {}
            for metric in metric_names:
                values = samples[name][metric]
                finite = values[np.isfinite(values)]
                if finite.size == 0:
                    lo = hi = None
                else:
                    lo_v, hi_v = np.percentile(finite, [2.5, 97.5])
                    lo, hi = round(float(lo_v), 6), round(float(hi_v), 6)
                summary[name][metric] = {
                    "point": point[name][metric],
                    "ci95_low": lo,
                    "ci95_high": hi,
                }
        delta_ci: Dict[str, Dict[str, object]] = {}
        for name, values in delta_samples.items():
            finite = values[np.isfinite(values)]
            lo, hi = np.percentile(finite, [2.5, 97.5]) if finite.size else (np.nan, np.nan)
            delta_ci[name] = {
                "point": round(float(point["thinking_off"]["brier"] - point[name]["brier"]), 6),
                "ci95_low": round(float(lo), 6),
                "ci95_high": round(float(hi), 6),
                "bootstrap_mean": round(float(np.nanmean(values)), 6),
            }
        return {
            "n_boot": int(n_boot),
            "n_clusters": int(len(unique)),
            "n_rows": int(len(sub_y)),
            "variants": summary,
            "delta_brier_off_minus_variant": delta_ci,
        }

    pooled = _bootstrap_subset(y, keys, probs, seed, compute_auc=True)
    result: Dict[str, object] = {
        "method": "cluster bootstrap over (horizon_key, row_order) blocks; 3 correlated symbols per block",
        "n_boot": int(n_boot),
        "seed": int(seed),
        "climatology_train_rate": round(float(climatology_rate), 6),
        "n_test_rows": int(len(y)),
        "n_test_clusters": int(len(set(keys.tolist()))),
        "pooled": pooled,
    }
    if include_by_horizon:
        by_horizon: Dict[str, object] = {}
        for idx, horizon in enumerate(HORIZONS):
            mask = frame["horizon_key"].to_numpy() == horizon
            if not bool(mask.any()):
                continue
            sub_frame = frame.loc[mask]
            sub_probs = {name: values[mask] for name, values in probs.items()}
            by_horizon[horizon] = _bootstrap_subset(
                sub_frame["target"].to_numpy(dtype=int),
                cluster_keys(sub_frame),
                sub_probs,
                int(seed) + 1000 + idx,
                compute_auc=False,
            )
        result["by_horizon"] = by_horizon
    return result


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
