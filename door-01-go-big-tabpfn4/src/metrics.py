#!/usr/bin/env python3
"""Metrics, calibration, UTC-day block bootstrap and disjoint step-15 subsets."""
from __future__ import annotations

import multiprocessing
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

try:
    from . import config
except ImportError:  # direct script execution
    import config  # type: ignore

EPS = 1e-6


def _r(value: Any, digits: int = 6) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return round(number, digits)


def _quantile_chunks(y_prob: np.ndarray, n_bins: int) -> List[np.ndarray]:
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


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = config.ECE_BINS) -> float:
    """Equal-frequency (quantile-bin) expected calibration error with 10 bins."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    total = float(len(y))
    if total == 0:
        return float("nan")
    ece = 0.0
    for idx in _quantile_chunks(p, n_bins):
        ece += (len(idx) / total) * abs(float(p[idx].mean()) - float(y[idx].mean()))
    return float(ece)


def reliability_bins(y_true: Sequence[Any], y_prob: Sequence[Any], n_bins: int = config.ECE_BINS) -> List[Dict[str, Any]]:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    bins: List[Dict[str, Any]] = []
    for number, idx in enumerate(_quantile_chunks(p, n_bins), start=1):
        bins.append(
            {
                "bin": number,
                "count": int(len(idx)),
                "mean_predicted": _r(float(p[idx].mean()), 6),
                "observed_frequency": _r(float(y[idx].mean()), 6),
            }
        )
    return bins


def compute_metrics(y_true: Sequence[Any], y_prob: Sequence[Any], reference_rate: float) -> Dict[str, Any]:
    """Accuracy, ROC-AUC, PR-AUC, Brier, BSS, log-loss and ECE10."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), EPS, 1.0 - EPS)
    if len(y) == 0:
        raise ValueError("empty evaluation subset")
    has_two_classes = len(np.unique(y)) == 2
    varying_scores = float(np.max(p) - np.min(p)) > 0.0
    auc = roc_auc_score(y, p) if (has_two_classes and varying_scores) else float("nan")
    pr_auc = average_precision_score(y, p) if (has_two_classes and varying_scores) else float("nan")
    accuracy = float(np.mean((p >= 0.5).astype(float) == y))
    brier = float(np.mean((y - p) ** 2))
    ref = float(np.clip(reference_rate, 0.0, 1.0))
    brier_reference = float(np.mean((y - ref) ** 2))
    bss = 1.0 - brier / brier_reference if brier_reference > 0 else float("nan")
    ll = float(log_loss(y, p, labels=[0, 1]))
    return {
        "n": int(len(y)),
        "positive_rate": _r(float(y.mean())),
        "reference_rate": _r(ref),
        "accuracy": _r(accuracy),
        "roc_auc": _r(auc),
        "pr_auc": _r(pr_auc),
        "brier": _r(brier),
        "brier_reference": _r(brier_reference),
        "bss": _r(bss),
        "log_loss": _r(ll),
        "ece": _r(expected_calibration_error(y, p, n_bins=config.ECE_BINS)),
        "ece_bins": int(config.ECE_BINS),
    }


def disjoint_step15_indices(timestamps: Sequence[Any], step_minutes: int = config.DISJOINT_STEP) -> np.ndarray:
    """Greedy selection of rows >= step_minutes apart (non-overlapping labels)."""
    ts = pd.to_datetime(pd.Series(list(timestamps)), utc=True)
    values = ts.astype("int64").to_numpy()
    if values.size == 0:
        return np.array([], dtype=int)
    order = np.argsort(values, kind="mergesort")
    values_sorted = values[order]
    step_ns = int(step_minutes) * 60 * 1_000_000_000
    chosen: List[int] = [int(order[0])]
    last = values_sorted[0]
    for pos in range(1, len(values_sorted)):
        if values_sorted[pos] - last >= step_ns:
            chosen.append(int(order[pos]))
            last = values_sorted[pos]
    return np.asarray(sorted(chosen), dtype=int)


def assign_utc_day_ids(timestamps: Sequence[Any]) -> np.ndarray:
    ts = pd.to_datetime(pd.Series(list(timestamps)), utc=True)
    return (ts.dt.floor("D").astype("int64") // (24 * 3600 * 1_000_000_000)).to_numpy()


def _fast_metrics_arrays(y: np.ndarray, p: np.ndarray, ref: float) -> Dict[str, float]:
    p_clip = np.clip(p, EPS, 1.0 - EPS)
    accuracy = float(np.mean((p_clip >= 0.5).astype(float) == y))
    brier = float(np.mean((y - p_clip) ** 2))
    brier_ref = float(np.mean((y - ref) ** 2))
    bss = 1.0 - brier / brier_ref if brier_ref > 0 else float("nan")
    ll = float(-np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))
    return {"accuracy": accuracy, "brier": brier, "bss": bss, "log_loss": ll}


def _bootstrap_chunk(args: Tuple[Any, ...]) -> Dict[str, Dict[str, List[float]]]:
    """Compute bootstrap metrics for a chunk of replicate indices (worker function)."""
    (
        rep_indices,
        base_seed,
        y,
        day_positions,
        n_days,
        series_names,
        series_arrays,
        references,
        varying,
        auc_names,
        metrics_list,
    ) = args
    boot: Dict[str, Dict[str, List[float]]] = {
        name: {m: [] for m in metrics_list} for name in series_names
    }
    for rep in rep_indices:
        rng = np.random.default_rng(int(base_seed) + int(rep))
        picks = rng.integers(0, n_days, size=n_days)
        idx = np.concatenate([day_positions[d] for d in picks])
        y_b = y[idx]
        two_class = len(np.unique(y_b)) == 2
        for name in series_names:
            p_b = np.asarray(series_arrays[name], dtype=float)[idx]
            res = _fast_metrics_arrays(y_b, p_b, float(references.get(name, 0.5)))
            for metric in ("accuracy", "brier", "bss", "log_loss"):
                if metric in boot[name]:
                    boot[name][metric].append(res[metric])
            if "roc_auc" in boot[name] or "pr_auc" in boot[name]:
                if two_class and name in auc_names and varying[name]:
                    p_clip = np.clip(p_b, EPS, 1.0 - EPS)
                    if "roc_auc" in boot[name]:
                        boot[name]["roc_auc"].append(float(roc_auc_score(y_b, p_clip)))
                    if "pr_auc" in boot[name]:
                        boot[name]["pr_auc"].append(float(average_precision_score(y_b, p_clip)))
                else:
                    if "roc_auc" in boot[name]:
                        boot[name]["roc_auc"].append(float("nan"))
                    if "pr_auc" in boot[name]:
                        boot[name]["pr_auc"].append(float("nan"))
    return boot


def day_block_bootstrap(
    y_true: Sequence[Any],
    timestamps: Sequence[Any],
    series: Dict[str, np.ndarray],
    references: Dict[str, float],
    comparisons: Sequence[Tuple[str, str, str]],
    n_replicates: int = config.BOOTSTRAP_REPLICATES,
    seed: int = config.BOOTSTRAP_SEED,
    metrics: Sequence[str] = ("accuracy", "roc_auc", "pr_auc", "brier", "bss", "log_loss"),
    auc_series: Optional[Sequence[str]] = None,
    workers: Optional[int] = None,
) -> Dict[str, Any]:
    """Paired 1,000-replicate UTC-day block bootstrap for metric deltas.

    ``comparisons`` is a list of (name, left_series, right_series); the delta
    is left - right. Blocks are UTC calendar days.
    """
    y = np.asarray(y_true, dtype=float)
    day_ids = assign_utc_day_ids(timestamps)
    unique_days, day_inverse = np.unique(day_ids, return_inverse=True)
    day_positions = [np.where(day_inverse == d)[0] for d in range(len(unique_days))]
    n_days = len(unique_days)
    series_names = sorted(series)
    auc_names = set(series_names if auc_series is None else auc_series)

    point: Dict[str, Dict[str, float]] = {}
    varying = {name: bool(float(np.max(series[name]) - np.min(series[name])) > 0.0) for name in series_names}
    for name in series_names:
        res = _fast_metrics_arrays(y, series[name], float(references.get(name, 0.5)))
        if len(np.unique(y)) == 2 and varying[name]:
            res["roc_auc"] = float(roc_auc_score(y, np.clip(series[name], EPS, 1.0 - EPS)))
            res["pr_auc"] = float(average_precision_score(y, np.clip(series[name], EPS, 1.0 - EPS)))
        else:
            res["roc_auc"] = float("nan")
            res["pr_auc"] = float("nan")
        point[name] = res

    metrics_list = list(metrics)
    series_arrays = {name: np.asarray(series[name], dtype=float) for name in series_names}
    if workers is None:
        workers = min(8, os.cpu_count() or 1) if int(n_replicates) >= 200 else 1
    workers = max(1, min(int(workers), int(n_replicates)))
    worker_boot: List[Dict[str, Dict[str, List[float]]]] = []
    if workers == 1:
        worker_boot.append(
            _bootstrap_chunk(
                (list(range(int(n_replicates))), int(seed), y, day_positions, n_days, series_names, series_arrays, references, varying, auc_names, metrics_list)
            )
        )
    else:
        chunks = [list(map(int, chunk)) for chunk in np.array_split(np.arange(int(n_replicates)), workers)]
        tasks = [
            (chunk, int(seed), y, day_positions, n_days, series_names, series_arrays, references, varying, auc_names, metrics_list)
            for chunk in chunks
            if chunk
        ]
        try:
            ctx = multiprocessing.get_context("fork")
            with ctx.Pool(processes=len(tasks)) as pool:
                worker_boot = pool.map(_bootstrap_chunk, tasks)
        except Exception:
            worker_boot = [
                _bootstrap_chunk(
                    (list(range(int(n_replicates))), int(seed), y, day_positions, n_days, series_names, series_arrays, references, varying, auc_names, metrics_list)
                )
            ]
    boot: Dict[str, Dict[str, List[float]]] = {name: {m: [] for m in metrics_list} for name in series_names}
    for part in worker_boot:
        for name in series_names:
            for m in metrics_list:
                boot[name][m].extend(part[name][m])

    comparison_out: Dict[str, Any] = {}
    for comp_name, left, right in comparisons:
        if left not in series or right not in series:
            continue
        block: Dict[str, Any] = {}
        for metric in metrics:
            if metric not in point[left] or metric not in point[right]:
                continue
            left_arr = np.asarray(boot[left].get(metric, []), dtype=float)
            right_arr = np.asarray(boot[right].get(metric, []), dtype=float)
            if left_arr.size == 0 or right_arr.size == 0:
                continue
            deltas = left_arr - right_arr
            deltas = deltas[np.isfinite(deltas)]
            if deltas.size == 0:
                continue
            delta_point = float(point[left][metric] - point[right][metric])
            block[metric] = {
                "delta": _r(delta_point),
                "ci_low": _r(float(np.quantile(deltas, 0.025))),
                "ci_high": _r(float(np.quantile(deltas, 0.975))),
                "bootstrap_mean": _r(float(deltas.mean())),
                "n_replicates": int(deltas.size),
            }
        comparison_out[comp_name] = {"left": left, "right": right, "metrics": block}

    return {
        "block_unit": "UTC calendar day",
        "n_replicates": int(n_replicates),
        "seed": int(seed),
        "n_blocks": int(n_days),
        "n_rows": int(len(y)),
        "metrics": metrics_list,
        "workers": int(workers),
        "series_point_metrics": {
            name: {m: _r(point[name].get(m)) for m in metrics if m in point[name]} for name in series_names
        },
        "comparisons": comparison_out,
        "ci": "percentile 2.5%-97.5% paired block bootstrap",
    }


def verify_no_boundary_leakage(dataset: pd.DataFrame, horizon: int = config.HORIZON_BARS) -> Dict[str, Any]:
    """Confirm that no earlier-split row sits within ``horizon`` bars of the next split."""
    checks: Dict[str, Any] = {}
    for left, right in (("train", "validation"), ("validation", "test")):
        left_ts = dataset.loc[dataset["split"] == left, "ts_utc"]
        right_ts = dataset.loc[dataset["split"] == right, "ts_utc"]
        if left_ts.empty or right_ts.empty:
            checks["%s_%s" % (left, right)] = {"ok": False, "reason": "empty split"}
            continue
        gap_minutes = (right_ts.min() - left_ts.max()).total_seconds() / 60.0
        checks["%s_%s" % (left, right)] = {
            "left_last_utc": left_ts.max().strftime("%Y-%m-%dT%H:%M:%SZ"),
            "right_first_utc": right_ts.min().strftime("%Y-%m-%dT%H:%M:%SZ"),
            "gap_minutes": round(float(gap_minutes), 3),
            "ok": bool(float(gap_minutes) > horizon),
        }
    return checks
