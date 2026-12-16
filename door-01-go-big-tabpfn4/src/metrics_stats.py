#!/usr/bin/env python3
"""Statistics, calibration, resampling and selectivity helpers for Door 01.

Extracted from ``benchmark_scaling.py``; the main script re-exports every
helper for backward compatibility.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

SEED = 20261216


RELIABILITY_BINS = 6


ECE_BINS = 10


LATENCY_REPEATS = 15


BOOTSTRAP_REPLICATES = 1000


BOOTSTRAP_SEED = SEED


BOOTSTRAP_METRICS: Tuple[str, ...] = ("roc_auc", "pr_auc", "brier", "bss")


SELECTIVE_THRESHOLDS: Tuple[float, ...] = (0.0, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30)


DISJOINT_STEP = 15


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


__all__ = [
    "RELIABILITY_BINS",
    "ECE_BINS",
    "LATENCY_REPEATS",
    "BOOTSTRAP_REPLICATES",
    "BOOTSTRAP_SEED",
    "BOOTSTRAP_METRICS",
    "SELECTIVE_THRESHOLDS",
    "DISJOINT_STEP",
    "SEED",
    "_r",
    "compute_metrics",
    "_quantile_chunks",
    "expected_calibration_error",
    "reliability_bins",
    "session_ids",
    "recency_weights",
    "disjoint_step15_indices",
    "_WeightedRankMetrics",
    "session_cluster_bootstrap",
    "selective_prediction_curve",
    "measure_latency",
    "_find_result",
    "_tail_summary",
]
