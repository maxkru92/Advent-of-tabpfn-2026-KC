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
* ``--live``: real TabPFN-4 inference through the official ``tabpfn`` package
  (local) or ``tabpfn_client`` (needs ``TABPFN_API_KEY`` in the environment).
  If neither backend is available the command exits nonzero with a clear
  message; it never silently falls back to the surrogate.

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

    def fit(self, X: pd.DataFrame, y: Sequence[Any]) -> "TabPFN4OfflineSurrogate":
        self.model.fit(X, np.asarray(y))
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

    def fit(self, X: pd.DataFrame, y: Sequence[Any]) -> "HistGradientBoostingArm":
        self.model.fit(X, np.asarray(y))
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

    def fit(self, X: pd.DataFrame, y: Sequence[Any]) -> "LogisticRegressionArm":
        self.model.fit(X, np.asarray(y))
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

    def fit(self, X: Any, y: Sequence[Any]) -> "TabPFN4LiveRunner":
        self.model.fit(self._to_matrix(X), np.asarray(y))
        self.classes_ = getattr(self.model, "classes_", None)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return np.asarray(self.model.predict_proba(self._to_matrix(X)), dtype=float)


def _make_live_tabpfn_classifier() -> Tuple[Any, str]:
    """Return a real TabPFN-4 classifier or raise RuntimeError (never fallback)."""
    try:
        from tabpfn import TabPFNClassifier  # type: ignore

        return TabPFNClassifier(), "tabpfn"
    except Exception:
        pass
    try:
        from tabpfn_client import TabPFNClassifier as ClientTabPFNClassifier  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "Live mode requires the `tabpfn` (local) or `tabpfn_client` package; neither is "
            "installed. Install `pip install tabpfn` or `pip install tabpfn-client` and set "
            "the TABPFN_API_KEY environment variable for the client, or run with `--offline-demo`."
        ) from exc
    if not os.environ.get("TABPFN_API_KEY"):
        raise RuntimeError(
            "tabpfn_client is installed but TABPFN_API_KEY is not set in the environment; "
            "set it for `--live` or run with `--offline-demo`."
        )
    return ClientTabPFNClassifier(), "tabpfn_client"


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

        for arm_id in arm_order:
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
    tail_analysis["headline"] = headline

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
                else "Live TabPFN-4 inference on the official splits."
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
            "tuning": "Fixed hyperparameters; no test-set tuning. Validation split not used for model selection in this benchmark.",
            "determinism": "Fixed seed; no wall-clock timestamps. Latency fields are measured timings and can vary slightly between runs.",
        },
        "embargo": embargo_meta,
        "regime_proxy": dict(proxy, test_high_vol_rows=int(test_high.sum()), test_normal_rows=int(test_normal.sum()), test_high_vol_share=_r(float(test_high.mean()))),
        "arms": arms_meta,
        "results": results,
        "tail_subsample_analysis": tail_analysis,
        "reliability_high_vol": reliability,
    }

    metrics_path = target_dir / "metrics.json"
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
    group.add_argument("--live", action="store_true", help="Use real TabPFN-4 via tabpfn / tabpfn_client (needs environment key for client).")
    group.add_argument("--offline-demo", action="store_true", help="Deterministic CPU-only offline-demo surrogate benchmark (default).")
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
