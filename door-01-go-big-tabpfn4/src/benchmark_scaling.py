#!/usr/bin/env python3
"""Door 01 — Go Big with TabPFN-4: embargoed context-scaling benchmark.

Runs an embargoed context-scaling curve on the official chronological split of
``shared/datasets/door01_go_big.parquet`` and writes ``results/metrics.json``.

Two honest execution modes are supported:

* ``--offline-demo`` (default): deterministic, CPU-only benchmark on the real
  official splits. The TabPFN-4 arm is an explicitly labelled offline surrogate
  (a scikit-learn HistGradientBoosting classifier with NaN-native inputs and a
  calibration-oriented configuration); HistGradientBoosting and Logistic
  Regression are the baseline arms. No API key is needed.
* ``--live``: real TabPFN-4 inference through ``tabpfn-client >= 0.11.2``
  (``TabPFNClassifier(model_path="v4_default")``; loads the repo-root ``.env``
  via ``python-dotenv`` and reads ``TABPFN_TOKEN`` or ``TABPFN_API_KEY``). If
  the client or credential is missing the command exits with code 2; it never
  silently falls back to the surrogate. Live predictions are cached under
  ``results/live_cache.npz`` so charts and post-processing are reproducible
  without paying for a refit.

Additional analyses: session-cluster bootstrap over test sessions (1,000
replicates, NY-time sessions), a disjoint every-15th-bar sensitivity check
(14/15-bar target overlap), selective prediction (``|p - 0.5| >= tau``
coverage vs directional accuracy / Brier / ECE), and a recency-weighted
TabPFN-4 arm on the full 74,579-row eligible train context (exponential
session-age decay; half-life selected on validation only).

Protocol
--------
* Official ``split`` column only: train -> context, validation untouched,
  test evaluated once. No test-set tuning.
* Embargo: the final train session before validation and every train row
  within 15 minutes (15-bar label horizon) of the first validation timestamp
  are removed. Each context of size k is the k most recent eligible train rows
  in chronological order (no shuffle), so the context never overlaps the
  validation/test period.
* Regime proxy (fit on eligible train only): high-volatility / gamma-stress is
  the top quartile of a train-standardised composite of VIX level, 60-minute
  realized volatility and RTH range. Missing VIX values are median-imputed
  with the eligible-train median.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# Keep BLAS/OpenMP single-threaded: lower overhead and stable timings on CPU.
for _thread_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_thread_var, "1")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent
DEFAULT_METRICS_PATH = DOOR_DIR / "results" / "metrics.json"
DATASET_REL = "shared/datasets/door01_go_big.parquet"
DATASET_PATH = REPO_ROOT / DATASET_REL

SEED = 20261216
HORIZON_BARS = 15
EMBARGO_MINUTES = 15
REQUESTED_CONTEXT_SIZES: Tuple[int, ...] = (2000, 5000, 10000, 25000, 50000, 74969)
CONTEXT_LABELS: Dict[int, str] = {
    2000: "2k",
    5000: "5k",
    10000: "10k",
    25000: "25k",
    50000: "50k",
    74969: "full",
}
CLASSIC_SUBSAMPLE_LIMIT = 10000
HIGH_VOL_QUANTILE = 0.75
RELIABILITY_BINS = 6
ECE_BINS = 10
LATENCY_REPEATS = 15
RECENCY_HALF_LIFE_CANDIDATES: Tuple[float, ...] = (10.0, 30.0, 90.0)
RECENCY_ARM_SUFFIX = "_recency"
BOOTSTRAP_REPLICATES = 1000
BOOTSTRAP_SEED = SEED
BOOTSTRAP_METRICS: Tuple[str, ...] = ("roc_auc", "pr_auc", "brier", "bss")
SELECTIVE_THRESHOLDS: Tuple[float, ...] = (0.0, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30)
DISJOINT_STEP = 15
LIVE_CREDIT_CAP = 250000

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

OFFLINE_ARM_ID = "tabpfn4_offline_surrogate"
LIVE_ARM_ID = "tabpfn4_live"
HGB_ARM_ID = "hist_gradient_boosting"
LOGREG_ARM_ID = "logistic_regression"
PRIMARY_ARM_ORDER = (OFFLINE_ARM_ID, HGB_ARM_ID, LOGREG_ARM_ID)
LIVE_ARM_ORDER = (LIVE_ARM_ID, HGB_ARM_ID, LOGREG_ARM_ID)

HGB_SURROGATE_PARAMS: Dict[str, Any] = {
    "max_iter": 55,
    "max_leaf_nodes": 15,
    "learning_rate": 0.07,
    "l2_regularization": 2.0,
    "max_bins": 64,
    "early_stopping": False,
    "random_state": SEED,
}
HGB_BASELINE_PARAMS: Dict[str, Any] = {
    "max_iter": 40,
    "max_leaf_nodes": 31,
    "learning_rate": 0.1,
    "max_bins": 64,
    "early_stopping": False,
    "random_state": SEED,
}
LOGREG_PARAMS: Dict[str, Any] = {
    "max_iter": 250,
    "C": 1.0,
    "solver": "lbfgs",
    "random_state": SEED,
}


# ---------------------------------------------------------------------------
# Data & splits
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Regime proxy (fit on eligible train only)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _r(value: float, digits: int = 6) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return round(number, digits)


def compute_metrics(y_true: Sequence[Any], y_prob: Sequence[Any], reference_rate: float) -> Dict[str, Any]:
    """Classification + calibration metrics on one split subset."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    if len(y) == 0:
        raise ValueError("empty evaluation subset")
    has_two_classes = len(np.unique(y)) == 2
    auc = roc_auc_score(y, p) if has_two_classes else float("nan")
    pr_auc = average_precision_score(y, p) if has_two_classes else float("nan")
    brier = float(np.mean((y - p) ** 2))
    reference_rate = float(np.clip(reference_rate, 0.0, 1.0))
    brier_reference = float(np.mean((y - reference_rate) ** 2))
    bss = 1.0 - brier / brier_reference if brier_reference > 0 else float("nan")
    ll = float(log_loss(y, p, labels=[0, 1]))
    return {
        "n": int(len(y)),
        "positive_rate": _r(float(y.mean())),
        "reference_rate": _r(reference_rate),
        "roc_auc": _r(auc),
        "pr_auc": _r(pr_auc),
        "brier": _r(brier),
        "brier_reference": _r(brier_reference),
        "bss": _r(bss),
        "log_loss": _r(ll),
        "ece": _r(expected_calibration_error(y, p, n_bins=ECE_BINS)),
        "ece_bins": int(ECE_BINS),
    }


def _quantile_chunks(y_prob: np.ndarray, n_bins: int) -> List[np.ndarray]:
    """Quantile-edged probability bins; ties collapse into one bin instead of splitting arbitrarily."""
    p = np.asarray(y_prob, dtype=float)
    if len(p) == 0:
        return []
    edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, int(n_bins) + 1)))
    if len(edges) <= 1:
        return [np.arange(len(p))]
    interior = edges[1:-1]
    assigned = np.searchsorted(interior, p, side="right")
    chunks: List[np.ndarray] = []
    for bin_index in range(len(interior) + 1):
        member = np.where(assigned == bin_index)[0]
        if len(member) > 0:
            chunks.append(member)
    return chunks


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = ECE_BINS) -> float:
    """Equal-frequency (quantile-bin) expected calibration error."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    total = float(len(y))
    ece = 0.0
    for idx in _quantile_chunks(p, n_bins):
        ece += (len(idx) / total) * abs(float(p[idx].mean()) - float(y[idx].mean()))
    return float(ece)


def reliability_bins(
    y_true: Sequence[Any],
    y_prob: Sequence[Any],
    n_bins: int = RELIABILITY_BINS,
) -> List[Dict[str, Any]]:
    """Reliability curve points: mean predicted vs observed positive frequency per bin."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    bins: List[Dict[str, Any]] = []
    for number, idx in enumerate(_quantile_chunks(p, n_bins), start=1):
        bins.append(
            {
                "bin": number,
                "count": int(len(idx)),
                "mean_predicted": _r(float(p[idx].mean()), 4),
                "observed_frequency": _r(float(y[idx].mean()), 4),
            }
        )
    return bins


# ---------------------------------------------------------------------------
# Session helpers, recency weights, resampling & selective prediction
# ---------------------------------------------------------------------------


def session_ids(frame: pd.DataFrame) -> pd.Series:
    """NY-time session date (YYYY-MM-DD) derived from ts_utc."""
    ts = pd.to_datetime(frame["ts_utc"])
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize("UTC")
    return ts.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")


def recency_weights(frame: pd.DataFrame, half_life_sessions: float) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Exponential session-age decay weights, normalised to mean 1."""
    if half_life_sessions <= 0:
        raise ValueError("half_life_sessions must be positive")
    sessions = session_ids(frame)
    unique_sessions = sorted(sessions.unique().tolist())
    index_of = {name: idx for idx, name in enumerate(unique_sessions)}
    order = sessions.map(index_of).to_numpy(dtype=float)
    age_sessions = (len(unique_sessions) - 1) - order
    raw = np.power(0.5, age_sessions / float(half_life_sessions))
    normalized = raw / float(raw.mean())
    summary = {
        "half_life_sessions": float(half_life_sessions),
        "n_sessions": int(len(unique_sessions)),
        "first_session_ny": unique_sessions[0],
        "last_session_ny": unique_sessions[-1],
        "min_weight": _r(float(normalized.min()), 6),
        "max_weight": _r(float(normalized.max()), 6),
        "mean_weight": _r(float(normalized.mean()), 6),
        "effective_sample_size": _r(float(normalized.sum() ** 2 / np.sum(normalized ** 2)), 1),
        "formula": "w_i proportional to 0.5 ** (age_sessions_i / half_life_sessions), normalised to mean 1; age_sessions = number of eligible train sessions after the row's NY session (0 = most recent session).",
    }
    return normalized, summary


def disjoint_step15_indices(frame: pd.DataFrame, step: int = DISJOINT_STEP) -> np.ndarray:
    """First bar of each NY session plus every `step`-th bar (disjoint 15-bar labels)."""
    sessions = session_ids(frame)
    values = sessions.to_numpy()
    chosen: List[int] = []
    for name in pd.unique(sessions):
        positions = np.where(values == name)[0]
        chosen.extend(positions[:: int(step)].tolist())
    return np.asarray(sorted(chosen), dtype=int)


class _WeightedRankMetrics:
    """Fast sample-weighted ROC-AUC, PR-AUC, Brier and BSS on a fixed score order."""

    def __init__(self, y_true: Sequence[Any], y_prob: Sequence[Any], reference_rate: float) -> None:
        y = np.asarray(y_true, dtype=float)
        p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
        self.reference_rate = float(np.clip(reference_rate, 0.0, 1.0))
        self.order = np.argsort(p, kind="mergesort")
        self.ys = y[self.order]
        self.ps = p[self.order]
        _, self.group_idx = np.unique(self.ps, return_inverse=True)
        self.n_groups = int(self.group_idx.max()) + 1 if len(self.group_idx) else 0
        self.sq = (self.ys - self.ps) ** 2
        self.ref_sq = (self.ys - self.reference_rate) ** 2

    def compute(self, weights: np.ndarray) -> Dict[str, float]:
        w = np.asarray(weights, dtype=float)[self.order]
        total_w = float(w.sum())
        if total_w <= 0:
            return {name: float("nan") for name in BOOTSTRAP_METRICS}
        wg = np.bincount(self.group_idx, weights=w, minlength=self.n_groups)
        posg = np.bincount(self.group_idx, weights=w * self.ys, minlength=self.n_groups)
        neg = wg - posg
        tp = float(posg.sum())
        tn = float(neg.sum())
        if tp <= 0 or tn <= 0:
            roc = float("nan")
        else:
            cum_neg = np.cumsum(neg)
            neg_below = cum_neg - neg
            roc = float(np.sum(posg * (neg_below + 0.5 * neg)) / (tp * tn))
        if tp <= 0:
            ap = float("nan")
        else:
            pos_desc = posg[::-1]
            w_desc = wg[::-1]
            valid = w_desc > 0
            pos_v = pos_desc[valid]
            w_v = w_desc[valid]
            cp = np.cumsum(pos_v)
            cw = np.cumsum(w_v)
            ap = float(np.sum((pos_v / tp) * (cp / cw)))
        brier = float(np.sum(w * self.sq) / total_w)
        ref_brier = float(np.sum(w * self.ref_sq) / total_w)
        bss = 1.0 - brier / ref_brier if ref_brier > 0 else float("nan")
        return {"roc_auc": roc, "pr_auc": ap, "brier": brier, "bss": bss}


def session_cluster_bootstrap(
    y_true: Sequence[Any],
    sessions: Sequence[Any],
    series: Dict[str, Dict[str, Any]],
    n_replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
    deltas: Sequence[Tuple[str, str, str]] = (),
) -> Dict[str, Any]:
    """Nonparametric session-cluster bootstrap with paired draws across series."""
    y = np.asarray(y_true, dtype=float)
    session_array = np.asarray(sessions)
    _, cluster_idx = np.unique(session_array, return_inverse=True)
    n_clusters = int(cluster_idx.max()) + 1 if len(cluster_idx) else 0
    rng = np.random.default_rng(int(seed))
    prepared = {
        name: _WeightedRankMetrics(y, spec["prob"], spec["reference_rate"])
        for name, spec in series.items()
    }
    ones = np.ones(len(y), dtype=float)
    point_values = {name: prep.compute(ones) for name, prep in prepared.items()}
    draws = {
        name: {metric: np.empty(int(n_replicates), dtype=float) for metric in BOOTSTRAP_METRICS}
        for name in prepared
    }
    for rep in range(int(n_replicates)):
        counts = np.bincount(
            rng.integers(0, n_clusters, size=n_clusters), minlength=n_clusters
        ).astype(float)
        cluster_weights = counts[cluster_idx]
        for name, prep in prepared.items():
            values = prep.compute(cluster_weights)
            for metric in BOOTSTRAP_METRICS:
                draws[name][metric][rep] = values[metric]
    summary_series: Dict[str, Any] = {}
    for name, spec in series.items():
        metrics_out: Dict[str, Any] = {}
        for metric in BOOTSTRAP_METRICS:
            arr = draws[name][metric]
            finite = arr[np.isfinite(arr)]
            metrics_out[metric] = {
                "point": _r(point_values[name][metric], 6),
                "ci_low": _r(float(np.percentile(finite, 2.5)), 6) if len(finite) else None,
                "ci_high": _r(float(np.percentile(finite, 97.5)), 6) if len(finite) else None,
                "boot_mean": _r(float(finite.mean()), 6) if len(finite) else None,
                "boot_std": _r(float(finite.std(ddof=1)), 6) if len(finite) > 1 else None,
            }
        summary_series[name] = {
            "context": spec.get("context"),
            "arm_id": spec.get("arm_id"),
            "reference_rate": _r(spec["reference_rate"], 6),
            "metrics": metrics_out,
        }
    delta_out: Dict[str, Any] = {}
    for label, left, right in deltas:
        if left not in draws or right not in draws:
            continue
        metrics_delta: Dict[str, Any] = {}
        for metric in BOOTSTRAP_METRICS:
            diff = draws[left][metric] - draws[right][metric]
            finite = diff[np.isfinite(diff)]
            metrics_delta[metric] = {
                "left": left,
                "right": right,
                "point": _r(point_values[left][metric] - point_values[right][metric], 6),
                "ci_low": _r(float(np.percentile(finite, 2.5)), 6) if len(finite) else None,
                "ci_high": _r(float(np.percentile(finite, 97.5)), 6) if len(finite) else None,
            }
        delta_out[label] = metrics_delta
    return {
        "method": (
            "Nonparametric session-cluster bootstrap: resample the %d test sessions (NY session date "
            "derived from ts_utc) with replacement, %d replicates; identical draws across series "
            "for paired deltas; percentile 95%% CI." % (n_clusters, int(n_replicates))
        ),
        "cluster_unit": "test session (America/New_York date derived from ts_utc)",
        "n_sessions": n_clusters,
        "n_replicates": int(n_replicates),
        "seed": int(seed),
        "series": summary_series,
        "deltas": delta_out,
    }


def selective_prediction_curve(
    y_true: Sequence[Any],
    y_prob: Sequence[Any],
    thresholds: Sequence[float] = SELECTIVE_THRESHOLDS,
) -> List[Dict[str, Any]]:
    """Coverage vs directional accuracy / Brier / ECE at confidence thresholds |p-0.5| >= tau."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    curve: List[Dict[str, Any]] = []
    for tau in thresholds:
        keep = np.abs(p - 0.5) >= float(tau)
        n_sel = int(keep.sum())
        if n_sel == 0:
            curve.append({
                "tau": float(tau),
                "n_selected": 0,
                "coverage": 0.0,
                "directional_accuracy": None,
                "brier": None,
                "ece": None,
            })
            continue
        yk = y[keep]
        pk = p[keep]
        pred = (pk > 0.5).astype(float)
        curve.append({
            "tau": float(tau),
            "n_selected": n_sel,
            "coverage": _r(float(n_sel) / float(len(y)), 6),
            "directional_accuracy": _r(float(np.mean(pred == yk)), 6),
            "brier": _r(float(np.mean((yk - pk) ** 2)), 6),
            "ece": (
                _r(expected_calibration_error(yk, pk, n_bins=min(ECE_BINS, max(2, n_sel))), 6)
                if n_sel >= 2
                else None
            ),
        })
    return curve


def resolve_metrics_path(target_dir: Path, mode: str) -> Path:
    """Keep a committed live metrics.json when an offline-demo check runs in-place."""
    metrics_path = Path(target_dir) / "metrics.json"
    if mode != "live" and metrics_path.is_file():
        try:
            existing = json.loads(metrics_path.read_text(encoding="utf-8"))
            if existing.get("meta", {}).get("live_tabpfn_used") is True:
                return Path(target_dir) / "metrics_offline_demo.json"
        except Exception:
            pass
    return metrics_path


# ---------------------------------------------------------------------------
# Models / arms
# ---------------------------------------------------------------------------


class _ProbaArm:
    """Common interface: fit(X, y) + predict_positive_proba(X) -> 1D array."""

    def predict_proba(self, X: Any) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def predict_positive_proba(self, X: Any) -> np.ndarray:
        proba = np.asarray(self.predict_proba(X), dtype=float)
        if proba.ndim == 1:
            return proba
        classes = getattr(self, "classes_", None)
        if classes is None:
            classes = getattr(getattr(self, "model", None), "classes_", [0, 1])
        classes = list(classes)
        if 1 in classes:
            return proba[:, classes.index(1)]
        return proba[:, -1]


class TabPFN4OfflineSurrogate(_ProbaArm):
    """Deterministic offline stand-in for TabPFN-4 (never reported as live)."""

    def __init__(self, seed: int = SEED, params: Optional[Dict[str, Any]] = None) -> None:
        config = dict(HGB_SURROGATE_PARAMS)
        if params:
            config.update(params)
        config["random_state"] = int(config.get("random_state", seed))
        self.params = config
        self.model = HistGradientBoostingClassifier(**config)
        self.classes_ = None

    def fit(self, X: pd.DataFrame, y: Sequence[Any], sample_weight: Optional[Sequence[Any]] = None) -> "TabPFN4OfflineSurrogate":
        weights = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
        self.model.fit(X, np.asarray(y), sample_weight=weights)
        self.classes_ = self.model.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X)


class HistGradientBoostingArm(_ProbaArm):
    def __init__(self, seed: int = SEED, params: Optional[Dict[str, Any]] = None) -> None:
        config = dict(HGB_BASELINE_PARAMS)
        if params:
            config.update(params)
        config["random_state"] = int(config.get("random_state", seed))
        self.params = config
        self.model = HistGradientBoostingClassifier(**config)

    def fit(self, X: pd.DataFrame, y: Sequence[Any], sample_weight: Optional[Sequence[Any]] = None) -> "HistGradientBoostingArm":
        weights = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
        self.model.fit(X, np.asarray(y), sample_weight=weights)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X)


class LogisticRegressionArm(_ProbaArm):
    def __init__(self, seed: int = SEED, params: Optional[Dict[str, Any]] = None) -> None:
        config = dict(LOGREG_PARAMS)
        if params:
            config.update(params)
        config["random_state"] = int(config.get("random_state", seed))
        self.params = config
        self.model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(**config),
        )

    def fit(self, X: pd.DataFrame, y: Sequence[Any], sample_weight: Optional[Sequence[Any]] = None) -> "LogisticRegressionArm":
        extras: Dict[str, Any] = {}
        if sample_weight is not None:
            extras["logisticregression__sample_weight"] = np.asarray(sample_weight, dtype=float)
        self.model.fit(X, np.asarray(y), **extras)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X)


class TabPFN4LiveRunner(_ProbaArm):
    """Adapter around the real TabPFN-4 classifier (tabpfn or tabpfn_client)."""

    def __init__(self, classifier: Any, backend: str) -> None:
        self.model = classifier
        self.backend = backend
        self.classes_ = getattr(classifier, "classes_", None)

    @staticmethod
    def _to_matrix(X: Any) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            return X.to_numpy()
        return np.asarray(X)

    def fit(self, X: Any, y: Sequence[Any], sample_weight: Optional[Sequence[Any]] = None) -> "TabPFN4LiveRunner":
        extras: Dict[str, Any] = {}
        if sample_weight is not None:
            extras["sample_weight"] = np.asarray(sample_weight, dtype=float)
        self.model.fit(X if isinstance(X, pd.DataFrame) else self._to_matrix(X), np.asarray(y), **extras)
        self.classes_ = getattr(self.model, "classes_", None)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        features = X if isinstance(X, pd.DataFrame) else self._to_matrix(X)
        return np.asarray(self.model.predict_proba(features), dtype=float)


def load_live_credential() -> Optional[str]:
    """Load the hosted TabPFN credential from environment or repo-root .env."""
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(REPO_ROOT / ".env", override=False)
    except Exception:
        pass
    return os.getenv("TABPFN_TOKEN") or os.getenv("TABPFN_API_KEY")


class LivePredictionCache:
    """Atomic cache of live probabilities and per-call metadata under results/."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.npz_path = self.directory / "live_cache.npz"
        self.meta_path = self.directory / "live_cache_meta.json"
        self.arrays: Dict[str, np.ndarray] = {}
        self.meta: Dict[str, Dict[str, Any]] = {}
        if self.npz_path.is_file() and self.meta_path.is_file():
            try:
                with np.load(self.npz_path, allow_pickle=False) as data:
                    self.arrays = {key: np.asarray(data[key], dtype=float) for key in data.files}
                loaded = json.loads(self.meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.meta = loaded
            except Exception:
                self.arrays = {}
                self.meta = {}

    def get(self, key: str) -> Optional[Tuple[np.ndarray, Dict[str, Any]]]:
        if key in self.arrays:
            return self.arrays[key], dict(self.meta.get(key, {}))
        return None

    def put(self, key: str, proba: np.ndarray, meta: Dict[str, Any]) -> None:
        self.arrays[key] = np.asarray(proba, dtype=float)
        self.meta[key] = dict(meta)
        tmp_npz = self.npz_path.with_name(self.npz_path.name + ".tmp.npz")
        with tmp_npz.open("wb") as handle:
            np.savez(handle, **self.arrays)
        os.replace(tmp_npz, self.npz_path)
        tmp_meta = self.meta_path.with_name(self.meta_path.name + ".tmp")
        tmp_meta.write_text(json.dumps(self.meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(tmp_meta, self.meta_path)


def estimate_live_cost(X_train: Any, X_test: Any) -> Optional[int]:
    """Server-side quota estimate for one fit+predict call (free; no data upload)."""
    try:
        from tabpfn_client import estimate_cost  # type: ignore

        response = estimate_cost(X_train, X_test)
        value = getattr(response, "estimated_cost", None)
        return int(value) if value is not None else None
    except Exception:
        return None


def _make_live_tabpfn_classifier() -> Tuple[Any, str]:
    """Return a real TabPFN-4 classifier or raise RuntimeError (never fallback)."""
    try:
        from tabpfn_client import TabPFNClassifier as ClientTabPFNClassifier  # type: ignore
        from tabpfn_client import set_access_token  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "Live mode requires the `tabpfn-client>=0.11.2` package. Install it with "
            "`uv pip install 'tabpfn-client>=0.11.2'` and set TABPFN_TOKEN or TABPFN_API_KEY "
            "in the repo-root .env (or environment), or run with `--offline-demo`."
        ) from exc
    credential_value = load_live_credential()
    if not credential_value:
        raise RuntimeError(
            "Live mode requires TABPFN_TOKEN or TABPFN_API_KEY in the environment or repo-root .env; "
            "set it for `--live` or run with `--offline-demo`."
        )
    set_access_token(credential_value)
    model_path = os.getenv("TABPFN_MODEL_PATH", "v4_default")
    classifier = ClientTabPFNClassifier(model_path=model_path, random_state=SEED)
    return classifier, "tabpfn_client:%s" % model_path


def _live_fit_predict(
    factory: Callable[[], Any],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_eval: pd.DataFrame,
    cache: LivePredictionCache,
    cache_key: str,
    sample_weight: Optional[np.ndarray],
    quiet: bool,
    live_state: Dict[str, Any],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Fit/predict through the live API with cache + quota guard (never logs secrets)."""
    cached = cache.get(cache_key)
    if cached is not None:
        proba, info = cached
        info["cache_hit"] = True
        live_state["cache_hits"] = int(live_state.get("cache_hits", 0)) + 1
        if not quiet:
            print("[door01] cache hit %s" % cache_key)
        return proba, info
    cost = estimate_live_cost(X_train, X_eval)
    existing_cost = sum(int(entry.get("estimated_cost_credits") or 0) for entry in cache.meta.values())
    if cost is not None and existing_cost + cost > LIVE_CREDIT_CAP:
        raise RuntimeError(
            "Live run stopped by credit guard: cached+new estimate %d > cap %d credits."
            % (existing_cost + cost, LIVE_CREDIT_CAP)
        )
    arm = factory()
    fit_start = time.perf_counter()
    arm.fit(X_train, y_train, sample_weight=sample_weight)
    fit_seconds = time.perf_counter() - fit_start
    predict_start = time.perf_counter()
    proba = np.asarray(arm.predict_positive_proba(X_eval), dtype=float)
    predict_seconds = time.perf_counter() - predict_start
    info = {
        "fit_seconds": round(fit_seconds, 3),
        "predict_seconds": round(predict_seconds, 3),
        "estimated_cost_credits": cost,
        "cache_hit": False,
    }
    cache.put(cache_key, proba, info)
    live_state["new_calls"] = int(live_state.get("new_calls", 0)) + 1
    if not quiet:
        print(
            "[door01] live %-28s fit=%.1fs predict=%.1fs est_cost=%s"
            % (cache_key, fit_seconds, predict_seconds, cost)
        )
    return proba, info


def build_arm_factories(mode: str, seed: int = SEED) -> Tuple[Dict[str, Callable[[], Any]], Dict[str, Dict[str, Any]], str]:
    if mode == "live":
        classifier, backend = _make_live_tabpfn_classifier()  # validate eagerly
        factories: Dict[str, Callable[[], Any]] = {
            LIVE_ARM_ID: lambda: TabPFN4LiveRunner(classifier, backend),
            HGB_ARM_ID: lambda: HistGradientBoostingArm(seed),
            LOGREG_ARM_ID: lambda: LogisticRegressionArm(seed),
        }
        meta = {
            LIVE_ARM_ID: {
                "display_name": "TabPFN-4 (live)",
                "family": "primary",
                "engine": "tabpfn_live",
                "backend": backend,
                "hyperparameters": {"backend": backend},
            },
            HGB_ARM_ID: {
                "display_name": "HistGradientBoosting baseline",
                "family": "baseline",
                "engine": "sklearn.ensemble.HistGradientBoostingClassifier",
                "hyperparameters": dict(HGB_BASELINE_PARAMS),
            },
            LOGREG_ARM_ID: {
                "display_name": "Logistic Regression baseline",
                "family": "baseline",
                "engine": "sklearn.linear_model.LogisticRegression",
                "hyperparameters": dict(LOGREG_PARAMS),
            },
        }
        return factories, meta, LIVE_ARM_ID

    factories = {
        OFFLINE_ARM_ID: lambda: TabPFN4OfflineSurrogate(seed),
        HGB_ARM_ID: lambda: HistGradientBoostingArm(seed),
        LOGREG_ARM_ID: lambda: LogisticRegressionArm(seed),
    }
    meta = {
        OFFLINE_ARM_ID: {
            "display_name": "TabPFN-4 · offline demo surrogate",
            "family": "primary",
            "engine": "sklearn.ensemble.HistGradientBoostingClassifier",
            "offline_surrogate": True,
            "disclosure": (
                "Offline demo surrogate on the real official splits; NOT a live TabPFN-4 API result. "
                "Use --live with tabpfn/tabpfn_client for real TabPFN-4 inference."
            ),
            "hyperparameters": dict(HGB_SURROGATE_PARAMS),
        },
        HGB_ARM_ID: {
            "display_name": "HistGradientBoosting baseline",
            "family": "baseline",
            "engine": "sklearn.ensemble.HistGradientBoostingClassifier",
            "hyperparameters": dict(HGB_BASELINE_PARAMS),
        },
        LOGREG_ARM_ID: {
            "display_name": "Logistic Regression baseline",
            "family": "baseline",
            "engine": "sklearn.linear_model.LogisticRegression",
            "hyperparameters": dict(LOGREG_PARAMS),
        },
    }
    return factories, meta, OFFLINE_ARM_ID


# ---------------------------------------------------------------------------
# Latency
# ---------------------------------------------------------------------------


def measure_latency(arm: Any, X_sample: pd.DataFrame, repeats: int = LATENCY_REPEATS) -> Dict[str, Any]:
    """Single-row inference latency (ms) + 1,000-row batch latency (ms)."""
    n = len(X_sample)
    if n == 0:
        raise ValueError("X_sample must be non-empty")
    for i in range(3):
        arm.predict_positive_proba(X_sample.iloc[[i % n]])
    timings: List[float] = []
    for i in range(int(repeats)):
        row = X_sample.iloc[[i % n]]
        start = time.perf_counter()
        arm.predict_positive_proba(row)
        timings.append((time.perf_counter() - start) * 1000.0)
    batch = X_sample.iloc[: min(1000, n)]
    start = time.perf_counter()
    arm.predict_positive_proba(batch)
    batch_ms = (time.perf_counter() - start) * 1000.0
    arr = np.asarray(timings, dtype=float)
    return {
        "unit": "ms",
        "repeats": int(repeats),
        "p50": _r(float(np.percentile(arr, 50)), 3),
        "p99": _r(float(np.percentile(arr, 99)), 3),
        "batch_1000_rows_ms": _r(batch_ms, 3),
        "measurement": "Single-row predict_positive_proba latency after 3 warm-up calls, first test rows; batch = first 1,000 test rows.",
    }


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------


def _find_result(results: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    for row in results:
        if row["context"]["label"] == label:
            return row
    raise KeyError("context label not found: %s" % label)


def _tail_summary(
    results: List[Dict[str, Any]],
    arm_id: str,
    regime: str,
    subject: str,
) -> Dict[str, Any]:
    ten_k = _find_result(results, "10k")
    full = _find_result(results, "full")
    a = ten_k["regime_metrics"][arm_id][regime]
    b = full["regime_metrics"][arm_id][regime]
    out: Dict[str, Any] = {"subject": subject}
    for key in ("pr_auc", "roc_auc", "brier", "bss", "log_loss", "ece"):
        va = a.get(key)
        vb = b.get(key)
        out["%s_10k" % key] = va
        out["%s_full" % key] = vb
        if va is not None and vb is not None:
            out["%s_gain_full_vs_10k" % key] = _r(vb - va)
    if a.get("brier") is not None and b.get("brier") is not None:
        out["brier_reduction_full_vs_10k"] = _r(a["brier"] - b["brier"])
    if a.get("ece") is not None and b.get("ece") is not None:
        out["ece_reduction_full_vs_10k"] = _r(a["ece"] - b["ece"])
    return out


def run_benchmark(
    mode: str = "offline_demo",
    out_dir: Optional[Path] = None,
    seed: int = SEED,
    quiet: bool = True,
) -> Dict[str, Any]:
    """Run the context-scaling benchmark and write ``metrics.json``."""
    if mode not in ("offline_demo", "live"):
        raise ValueError("mode must be 'offline_demo' or 'live'")
    target_dir = Path(out_dir) if out_dir is not None else (DOOR_DIR / "results")
    target_dir.mkdir(parents=True, exist_ok=True)
    # Validate the live backend eagerly so --live fails fast and clearly.
    factories, arms_meta, primary_arm_id = build_arm_factories(mode, seed)
    arm_order = [primary_arm_id, HGB_ARM_ID, LOGREG_ARM_ID]
    recency_arm_id = primary_arm_id + RECENCY_ARM_SUFFIX
    arms_meta[recency_arm_id] = dict(arms_meta[primary_arm_id])
    arms_meta[recency_arm_id]["display_name"] = arms_meta[primary_arm_id]["display_name"] + " · recency-weighted"
    arms_meta[recency_arm_id]["family"] = "primary_recency_variant"
    arms_meta[recency_arm_id]["sample_weight"] = (
        "Exponential session-age decay (half-life selected on validation only); weights normalised to mean 1."
    )
    live_cache = LivePredictionCache(target_dir) if mode == "live" else None
    live_state: Dict[str, Any] = {"new_calls": 0, "cache_hits": 0}
    test_probas: Dict[str, Dict[str, np.ndarray]] = {}
    context_refs: Dict[str, Dict[str, float]] = {}

    frame = load_dataset()
    train = frame[frame["split"] == "train"].copy()
    validation = frame[frame["split"] == "validation"].copy()
    test = frame[frame["split"] == "test"].copy()
    eligible, embargo_meta = apply_embargo(train, validation)
    proxy = fit_regime_proxy(eligible)

    X_test = test[list(FEATURE_COLUMNS)]
    y_test = test["target"].to_numpy(dtype=int)
    test_high = high_vol_mask(test, proxy)
    test_normal = ~test_high
    if test_high.sum() == 0 or test_normal.sum() == 0:
        raise RuntimeError("Regime proxy produced an empty test regime slice")
    latency_sample = X_test.iloc[: min(40, len(X_test))].reset_index(drop=True)

    results: List[Dict[str, Any]] = []
    reliability: Dict[str, Any] = {}

    for requested in REQUESTED_CONTEXT_SIZES:
        label = CONTEXT_LABELS[requested]
        ctx = sample_context(eligible, requested)
        actual_rows = int(len(ctx))
        ctx_high = high_vol_mask(ctx, proxy)
        ctx_normal = ~ctx_high
        y_ctx = ctx["target"].to_numpy(dtype=float)
        reference_overall = float(y_ctx.mean())
        reference_high = float(y_ctx[ctx_high].mean()) if ctx_high.any() else reference_overall
        reference_normal = float(y_ctx[ctx_normal].mean()) if ctx_normal.any() else reference_overall

        context_meta = {
            "label": label,
            "requested_rows": int(requested),
            "actual_rows": actual_rows,
            "is_full_context": label == "full",
            "first_timestamp_utc": _iso_z(ctx["ts_utc"].iloc[0]),
            "last_timestamp_utc": _iso_z(ctx["ts_utc"].iloc[-1]),
            "positive_rate": _r(reference_overall),
            "high_vol_rows": int(ctx_high.sum()),
            "normal_rows": int(ctx_normal.sum()),
        }

        arm_metrics: Dict[str, Any] = {}
        regime_metrics: Dict[str, Any] = {}
        if label in ("10k", "full"):
            test_probas[label] = {}
            context_refs[label] = {
                "overall": reference_overall,
                "high_volatility_stress": reference_high,
                "normal": reference_normal,
            }

        for arm_id in arm_order:
            if mode == "live" and arm_id == primary_arm_id:
                assert live_cache is not None
                proba, live_info = _live_fit_predict(
                    factories[arm_id],
                    ctx[list(FEATURE_COLUMNS)],
                    ctx["target"].to_numpy(dtype=int),
                    X_test,
                    live_cache,
                    "ctx_%s" % label,
                    None,
                    quiet,
                    live_state,
                )
                overall = compute_metrics(y_test, proba, reference_overall)
                predict_ms = float(live_info.get("predict_seconds") or 0.0) * 1000.0
                overall["inference_latency_ms"] = {
                    "unit": "ms",
                    "repeats": 1,
                    "p50": _r(predict_ms, 3),
                    "p99": _r(predict_ms, 3),
                    "batch_1000_rows_ms": None,
                    "measurement": (
                        "Wall-clock of the single full-test live API predict call (includes network); "
                        "repeated single-row probes skipped to avoid extra quota. p50 equals p99 because only one timed call."
                    ),
                }
            else:
                arm = factories[arm_id]()
                arm.fit(ctx[list(FEATURE_COLUMNS)], y_ctx)
                proba = np.asarray(arm.predict_positive_proba(X_test), dtype=float)
                overall = compute_metrics(y_test, proba, reference_overall)
                overall["inference_latency_ms"] = measure_latency(arm, latency_sample)
            high = compute_metrics(y_test[test_high], proba[test_high], reference_high)
            normal = compute_metrics(y_test[test_normal], proba[test_normal], reference_normal)
            arm_metrics[arm_id] = overall
            regime_metrics[arm_id] = {
                "high_volatility_stress": high,
                "normal": normal,
            }
            if label in ("10k", "full"):
                test_probas[label][arm_id] = proba
            if arm_id in (primary_arm_id, HGB_ARM_ID) and label in ("10k", "full"):
                reliability["%s::%s" % (arm_id, label)] = {
                    "arm_id": arm_id,
                    "context_label": label,
                    "regime": "high_volatility_stress",
                    "n": int(test_high.sum()),
                    "bins": reliability_bins(y_test[test_high], proba[test_high], n_bins=RELIABILITY_BINS),
                    "ece": high["ece"],
                    "brier": high["brier"],
                    "pr_auc": high["pr_auc"],
                }
            if not quiet:
                print(
                    "[door01] %-4s %-28s PR-AUC=%.4f Brier=%.4f BSS=%.4f ECE=%.4f"
                    % (label, arm_id, overall["pr_auc"], overall["brier"], overall["bss"], overall["ece"])
                )

        results.append(
            {
                "context": context_meta,
                "metrics": arm_metrics,
                "regime_metrics": regime_metrics,
            }
        )

    full_row = _find_result(results, "full")
    ten_row = _find_result(results, "10k")

    def _metric_deltas(left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for key in ("roc_auc", "pr_auc", "brier", "bss", "log_loss", "ece"):
            a = left.get(key)
            b = right.get(key)
            out["%s_delta" % key] = _r(a - b) if a is not None and b is not None else None
        return out

    # ------------------------------------------------------------------
    # Recency-weighted arm on the full legal 74,579-row eligible context
    # ------------------------------------------------------------------
    full_ctx = sample_context(eligible, 74969)
    X_full = full_ctx[list(FEATURE_COLUMNS)]
    y_full = full_ctx["target"].to_numpy(dtype=int)
    y_full_float = y_full.astype(float)
    full_high_mask = high_vol_mask(full_ctx, proxy)
    full_normal_mask = ~full_high_mask
    ref_full_overall = float(y_full_float.mean())
    ref_full_high = float(y_full_float[full_high_mask].mean()) if full_high_mask.any() else ref_full_overall
    ref_full_normal = float(y_full_float[full_normal_mask].mean()) if full_normal_mask.any() else ref_full_overall
    X_valid = validation[list(FEATURE_COLUMNS)]
    y_valid = validation["target"].to_numpy(dtype=int)
    y_valid_float = y_valid.astype(float)
    ref_valid = float(y_valid_float.mean())

    validation_results: List[Dict[str, Any]] = []
    if mode == "live":
        assert live_cache is not None
        val_unw_proba, _ = _live_fit_predict(
            factories[primary_arm_id], X_full, y_full, X_valid, live_cache,
            "recency_val_unweighted", None, quiet, live_state,
        )
    else:
        val_unw_arm = factories[primary_arm_id]()
        val_unw_arm.fit(X_full, y_full_float)
        val_unw_proba = np.asarray(val_unw_arm.predict_positive_proba(X_valid), dtype=float)
    val_unw_metrics = compute_metrics(y_valid_float, val_unw_proba, ref_valid)
    validation_results.append({
        "arm": "unweighted_full",
        "half_life_sessions": None,
        "selected": False,
        "brier": val_unw_metrics["brier"],
        "pr_auc": val_unw_metrics["pr_auc"],
        "roc_auc": val_unw_metrics["roc_auc"],
        "log_loss": val_unw_metrics["log_loss"],
        "ece": val_unw_metrics["ece"],
        "n": val_unw_metrics["n"],
    })

    candidate_weights: Dict[float, Tuple[np.ndarray, Dict[str, Any]]] = {}
    for half_life in RECENCY_HALF_LIFE_CANDIDATES:
        half_life_value = float(half_life)
        weights_hl, weight_summary = recency_weights(full_ctx, half_life_value)
        candidate_weights[half_life_value] = (weights_hl, weight_summary)
        if mode == "live":
            assert live_cache is not None
            val_proba_hl, _ = _live_fit_predict(
                factories[primary_arm_id], X_full, y_full, X_valid, live_cache,
                "recency_val_hl_%g" % half_life_value, weights_hl, quiet, live_state,
            )
        else:
            val_arm_hl = factories[primary_arm_id]()
            val_arm_hl.fit(X_full, y_full_float, sample_weight=weights_hl)
            val_proba_hl = np.asarray(val_arm_hl.predict_positive_proba(X_valid), dtype=float)
        metrics_hl = compute_metrics(y_valid_float, val_proba_hl, ref_valid)
        validation_results.append({
            "arm": "half_life_%g_sessions" % half_life_value,
            "half_life_sessions": half_life_value,
            "selected": False,
            "brier": metrics_hl["brier"],
            "pr_auc": metrics_hl["pr_auc"],
            "roc_auc": metrics_hl["roc_auc"],
            "log_loss": metrics_hl["log_loss"],
            "ece": metrics_hl["ece"],
            "n": metrics_hl["n"],
        })

    candidates_only = [row for row in validation_results if row["half_life_sessions"] is not None]
    best_candidate = min(
        candidates_only,
        key=lambda row: (float(row["brier"]), -float(row["half_life_sessions"])),
    )
    best_candidate["selected"] = True
    selected_half_life = float(best_candidate["half_life_sessions"])
    selected_weights, selected_weight_summary = candidate_weights[selected_half_life]

    if mode == "live":
        assert live_cache is not None
        recency_cache_key = "recency_test_hl_%g" % selected_half_life
        recency_test_proba, recency_live_info = _live_fit_predict(
            factories[primary_arm_id], X_full, y_full, X_test, live_cache,
            recency_cache_key, selected_weights, quiet, live_state,
        )
        recency_overall = compute_metrics(y_test, recency_test_proba, ref_full_overall)
        predict_ms = float(recency_live_info.get("predict_seconds") or 0.0) * 1000.0
        recency_overall["inference_latency_ms"] = {
            "unit": "ms",
            "repeats": 1,
            "p50": _r(predict_ms, 3),
            "p99": _r(predict_ms, 3),
            "batch_1000_rows_ms": None,
            "measurement": (
                "Wall-clock of the single full-test live API predict call (includes network); "
                "repeated single-row probes skipped to avoid extra quota. p50 equals p99 because only one timed call."
            ),
        }
    else:
        recency_cache_key = None
        recency_arm = factories[primary_arm_id]()
        recency_arm.fit(X_full, y_full_float, sample_weight=selected_weights)
        recency_test_proba = np.asarray(recency_arm.predict_positive_proba(X_test), dtype=float)
        recency_overall = compute_metrics(y_test, recency_test_proba, ref_full_overall)
        recency_overall["inference_latency_ms"] = measure_latency(recency_arm, latency_sample)

    recency_high = compute_metrics(y_test[test_high], recency_test_proba[test_high], ref_full_high)
    recency_normal = compute_metrics(y_test[test_normal], recency_test_proba[test_normal], ref_full_normal)
    reliability["%s::full_recency" % primary_arm_id] = {
        "arm_id": recency_arm_id,
        "context_label": "full_recency",
        "regime": "high_volatility_stress",
        "n": int(test_high.sum()),
        "bins": reliability_bins(y_test[test_high], recency_test_proba[test_high], n_bins=RELIABILITY_BINS),
        "ece": recency_high["ece"],
        "brier": recency_high["brier"],
        "pr_auc": recency_high["pr_auc"],
    }

    recency_block: Dict[str, Any] = {
        "arm_id": recency_arm_id,
        "display_name": arms_meta[recency_arm_id]["display_name"],
        "method": (
            "Exponential session-age decay sample_weight on the full 74,579-row eligible train context: "
            "w_i proportional to 0.5 ** (age_sessions_i / half_life_sessions), normalised to mean 1; "
            "age_sessions = number of eligible train sessions after the row's NY session (0 = most recent)."
        ),
        "selection_metric": "Validation Brier (lower is better); ties broken by larger half-life.",
        "half_life_candidates_sessions": [float(v) for v in RECENCY_HALF_LIFE_CANDIDATES],
        "validation_results": validation_results,
        "selected_half_life_sessions": selected_half_life,
        "selected_weight_summary": selected_weight_summary,
        "test_metrics": recency_overall,
        "regime_metrics": {
            "high_volatility_stress": recency_high,
            "normal": recency_normal,
        },
        "comparison_vs_unweighted_full": _metric_deltas(
            recency_overall, full_row["metrics"][primary_arm_id]
        ),
        "comparison_vs_10k": _metric_deltas(
            recency_overall, ten_row["metrics"][primary_arm_id]
        ),
        "live_cache_key": recency_cache_key,
    }

    # ------------------------------------------------------------------
    # Session-cluster bootstrap (test sessions, 1,000 replicates)
    # ------------------------------------------------------------------
    test_sessions_array = session_ids(test).to_numpy()
    boot_series: Dict[str, Dict[str, Any]] = {}

    def _add_boot(name: str, context_label: str, arm_id: str, proba: np.ndarray, ref: float) -> None:
        boot_series[name] = {
            "prob": proba,
            "reference_rate": float(ref),
            "context": context_label,
            "arm_id": arm_id,
        }

    if "10k" in test_probas:
        _add_boot("primary_10k", "10k", primary_arm_id, test_probas["10k"][primary_arm_id], context_refs["10k"]["overall"])
        _add_boot("hgb_10k", "10k", HGB_ARM_ID, test_probas["10k"][HGB_ARM_ID], context_refs["10k"]["overall"])
    _add_boot("primary_full", "full", primary_arm_id, test_probas["full"][primary_arm_id], context_refs["full"]["overall"])
    _add_boot("hgb_full", "full", HGB_ARM_ID, test_probas["full"][HGB_ARM_ID], context_refs["full"]["overall"])
    _add_boot("logreg_full", "full", LOGREG_ARM_ID, test_probas["full"][LOGREG_ARM_ID], context_refs["full"]["overall"])
    _add_boot("recency_full", "full_recency", recency_arm_id, recency_test_proba, ref_full_overall)
    bootstrap_block = session_cluster_bootstrap(
        y_test.astype(float),
        test_sessions_array,
        boot_series,
        n_replicates=BOOTSTRAP_REPLICATES,
        seed=BOOTSTRAP_SEED,
        deltas=[
            ("full_minus_10k", "primary_full", "primary_10k"),
            ("recency_minus_full", "recency_full", "primary_full"),
            ("primary_minus_hgb_full", "primary_full", "hgb_full"),
        ],
    )

    # ------------------------------------------------------------------
    # Disjoint step=15 sensitivity check (removes 14/15-bar overlap)
    # ------------------------------------------------------------------
    d_idx = disjoint_step15_indices(test, step=DISJOINT_STEP)
    disjoint_results: Dict[str, Any] = {}
    for label in ("10k", "full"):
        if label in test_probas:
            disjoint_results[label] = {
                arm_id: compute_metrics(
                    y_test[d_idx], proba[d_idx], context_refs[label]["overall"]
                )
                for arm_id, proba in test_probas[label].items()
            }
    disjoint_results["full_recency"] = {
        recency_arm_id: compute_metrics(y_test[d_idx], recency_test_proba[d_idx], ref_full_overall)
    }
    disjoint_block: Dict[str, Any] = {
        "step_bars": int(DISJOINT_STEP),
        "rule": (
            "First bar of each NY session plus every 15th bar within the session; non-overlapping "
            "15-bar forward-label windows."
        ),
        "n_rows": int(len(d_idx)),
        "n_sessions": int(len(np.unique(test_sessions_array[d_idx]))),
        "results": disjoint_results,
    }

    # ------------------------------------------------------------------
    # Selective prediction curves (coverage vs accuracy / Brier / ECE)
    # ------------------------------------------------------------------
    selective_block: Dict[str, Any] = {
        "definition": (
            "Retain test rows with |p - 0.5| >= tau; directional prediction = 1[p > 0.5] "
            "(p == 0.5 maps to 0); coverage = retained / 16,800; Brier and ECE computed on retained rows."
        ),
        "thresholds": [float(t) for t in SELECTIVE_THRESHOLDS],
        "curves": {},
    }
    for label in ("10k", "full"):
        if label in test_probas:
            selective_block["curves"][label] = {
                arm_id: selective_prediction_curve(y_test, proba, SELECTIVE_THRESHOLDS)
                for arm_id, proba in test_probas[label].items()
            }
    selective_block["curves"]["full_recency"] = {
        recency_arm_id: selective_prediction_curve(y_test, recency_test_proba, SELECTIVE_THRESHOLDS)
    }

    arms_for_tail = [
        (primary_arm_id, "tabpfn4"),
        (HGB_ARM_ID, "hist_gradient_boosting"),
        (LOGREG_ARM_ID, "logistic_regression"),
    ]
    tail_analysis: Dict[str, Any] = {
        "comparison": "10k classic subsample vs full embargoed context",
        "high_volatility_stress": {},
        "normal": {},
    }
    for arm_id, short in arms_for_tail:
        tail_analysis["high_volatility_stress"][short] = _tail_summary(
            results, arm_id, "high_volatility_stress", arm_id
        )
        tail_analysis["normal"][short] = _tail_summary(results, arm_id, "normal", arm_id)

    hi_head = tail_analysis["high_volatility_stress"]["tabpfn4"]
    headline = (
        "High-vol stress regime: 10k -> full context lifts %s PR-AUC from %s to %s and BSS from %s to %s, "
        "cuts Brier from %s to %s and ECE from %s to %s."
        % (
            arms_meta[primary_arm_id]["display_name"],
            hi_head.get("pr_auc_10k"),
            hi_head.get("pr_auc_full"),
            hi_head.get("bss_10k"),
            hi_head.get("bss_full"),
            hi_head.get("brier_10k"),
            hi_head.get("brier_full"),
            hi_head.get("ece_10k"),
            hi_head.get("ece_full"),
        )
    )
    headline += (
        " Recency-weighted full-context arm (half-life %g sessions selected on validation): high-vol PR-AUC %s, "
        "BSS %s, ECE %s (unweighted full: PR-AUC %s, BSS %s, ECE %s)."
        % (
            selected_half_life,
            recency_high.get("pr_auc"),
            recency_high.get("bss"),
            recency_high.get("ece"),
            full_row["regime_metrics"][primary_arm_id]["high_volatility_stress"].get("pr_auc"),
            full_row["regime_metrics"][primary_arm_id]["high_volatility_stress"].get("bss"),
            full_row["regime_metrics"][primary_arm_id]["high_volatility_stress"].get("ece"),
        )
    )
    tail_analysis["headline"] = headline

    live_api_block: Optional[Dict[str, Any]] = None
    if mode == "live" and live_cache is not None:
        used_keys = ["ctx_%s" % CONTEXT_LABELS[r] for r in REQUESTED_CONTEXT_SIZES]
        used_keys.append("recency_val_unweighted")
        used_keys.extend("recency_val_hl_%g" % float(hl) for hl in RECENCY_HALF_LIFE_CANDIDATES)
        used_keys.append("recency_test_hl_%g" % selected_half_life)
        calls: Dict[str, Any] = {}
        total_est = 0
        for key in used_keys:
            info = dict(live_cache.meta.get(key, {}))
            info.pop("cache_hit", None)
            calls[key] = info
            if info.get("estimated_cost_credits") is not None:
                total_est += int(info["estimated_cost_credits"])
        live_api_block = {
            "client": "tabpfn_client",
            "model_path": os.getenv("TABPFN_MODEL_PATH", "v4_default"),
            "cache_file": "live_cache.npz",
            "calls": calls,
            "estimated_credits_total_for_artifacts": int(total_est),
            "new_api_calls_this_run": int(live_state.get("new_calls", 0)),
            "cache_hits_this_run": int(live_state.get("cache_hits", 0)),
            "credit_cap": LIVE_CREDIT_CAP,
            "note": "Quota estimated with tabpfn_client.estimate_cost before each call; cached probabilities are reused on reruns.",
        }

    dataset_bytes = DATASET_PATH.read_bytes() if DATASET_PATH.is_file() else b""
    payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "door": "door-01-go-big-tabpfn4",
        "meta": {
            "execution_mode": "live" if mode == "live" else "offline_demo",
            "live_tabpfn_used": bool(mode == "live"),
            "tabpfn_arm_id": primary_arm_id,
            "tabpfn_engine_label": arms_meta[primary_arm_id]["display_name"],
            "offline_surrogate": bool(mode != "live"),
            "disclosure": (
                "Offline-demo benchmark on the real official splits using an explicit sklearn surrogate for "
                "the TabPFN-4 arm (not a live TabPFN-4 API result). Run with --live for real TabPFN-4 inference."
                if mode != "live"
                else (
                    "Live TabPFN-4 API inference via tabpfn-client (model_path=v4_default) on the official "
                    "chronological splits; predictions cached in results/live_cache.npz."
                )
            ),
            "seed": int(seed),
            "dataset": DATASET_REL,
            "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
            "split_policy": "Official chronological 70/15/15 split column; validation left untouched; test evaluated once.",
            "split_rows": {name: int((frame["split"] == name).sum()) for name in ("train", "validation", "test")},
            "features": list(FEATURE_COLUMNS),
            "feature_count": len(FEATURE_COLUMNS),
            "target": "target = 1 if ES close 15 bars ahead within the same RTH session is higher, else 0",
            "context_sizes_requested": [int(v) for v in REQUESTED_CONTEXT_SIZES],
            "classic_subsample_limit": CLASSIC_SUBSAMPLE_LIMIT,
            "tuning": (
                "Scaling and baseline hyperparameters fixed; recency half-life selected on validation only "
                "(lowest validation Brier); test split evaluated once and never used for selection."
            ),
            "determinism": (
                "Fixed seed; model fits/predictions deterministic in offline-demo. Live mode caches API predictions "
                "and per-call timing in results/live_cache.npz/.json; latency fields are measured wall-clock and "
                "vary across fresh fits."
            ),
        },
        "embargo": embargo_meta,
        "regime_proxy": dict(proxy, test_high_vol_rows=int(test_high.sum()), test_normal_rows=int(test_normal.sum()), test_high_vol_share=_r(float(test_high.mean()))),
        "arms": arms_meta,
        "results": results,
        "tail_subsample_analysis": tail_analysis,
        "reliability_high_vol": reliability,
        "recency_weighting": recency_block,
        "session_cluster_bootstrap": bootstrap_block,
        "disjoint_step15": disjoint_block,
        "selective_prediction": selective_block,
        "live_api": live_api_block,
    }

    metrics_path = resolve_metrics_path(target_dir, mode)
    tmp_path = metrics_path.with_name(metrics_path.name + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, metrics_path)

    if not quiet:
        try:
            shown = metrics_path.resolve().relative_to(REPO_ROOT).as_posix()
        except ValueError:
            shown = metrics_path.name
        print("[door01] wrote %s" % shown)
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Door 01 — embargoed context-scaling benchmark (offline-demo surrogate or live TabPFN-4)."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--live", action="store_true", help="Use real TabPFN-4 via tabpfn-client>=0.11.2 (model_path=v4_default; .env credential).")
    group.add_argument("--offline-demo", action="store_true", help="Seeded CPU-only offline-demo surrogate benchmark (default; preserves a committed live metrics.json).")
    parser.add_argument("--out-dir", default=None, help="Output directory for metrics.json (default: door-01-go-big-tabpfn4/results).")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output.")
    args = parser.parse_args(argv)
    mode = "live" if args.live else "offline_demo"
    started = time.perf_counter()
    try:
        payload = run_benchmark(mode=mode, out_dir=Path(args.out_dir) if args.out_dir else None, quiet=args.quiet)
    except RuntimeError as exc:
        print("[door01] ERROR: %s" % exc, file=sys.stderr)
        return 2
    elapsed = time.perf_counter() - started
    if not args.quiet:
        meta = payload["meta"]
        print("[door01] mode=%s live_tabpfn_used=%s runtime=%.2fs" % (meta["execution_mode"], meta["live_tabpfn_used"], elapsed))
        print("[door01] %s" % payload["tail_subsample_analysis"]["headline"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
