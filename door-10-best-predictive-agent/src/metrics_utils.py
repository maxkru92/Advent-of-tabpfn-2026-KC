"""Metric, calibration and uncertainty helpers for Door 10 (binary classification)."""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

Z_90 = 1.6448536269514722


def clip_probs(probs: Any, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(probs, dtype=float), eps, 1.0 - eps)


def expected_calibration_error(y_true: Any, probs: Any, n_bins: int = 10) -> float:
    """Equal-width ECE over [0, 1]."""
    y = np.asarray(y_true, dtype=float).reshape(-1)
    p = np.asarray(probs, dtype=float).reshape(-1)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        count = int(mask.sum())
        if count:
            ece += (count / n) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def _round_or_none(value: Optional[float], digits: int = 4) -> Optional[float]:
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), digits)


def binary_metrics(y_true: Any, probs: Any, brier_reference: Optional[float] = None) -> Dict[str, Any]:
    """Return ROC-AUC, PR-AUC, Brier, BSS, Log-Loss, ECE and summary stats."""
    y = np.asarray(y_true, dtype=int).reshape(-1)
    p = clip_probs(probs).reshape(-1)
    if len(y) == 0:
        raise ValueError("binary_metrics needs at least one row")
    brier = float(brier_score_loss(y, p))
    ll = float(log_loss(y, p, labels=[0, 1]))
    brier_ref = float(brier_reference) if brier_reference is not None else float(brier_score_loss(y, np.full(len(y), y.mean())))
    bss = 1.0 - brier / brier_ref if brier_ref > 0 else None
    roc_auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None
    pr_auc = float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else None
    return {
        "n": int(len(y)),
        "positive_rate": round(float(y.mean()), 4),
        "roc_auc": _round_or_none(roc_auc),
        "pr_auc": _round_or_none(pr_auc),
        "brier": round(brier, 4),
        "brier_reference": round(brier_ref, 4),
        "bss": _round_or_none(bss),
        "log_loss": round(ll, 4),
        "ece": round(expected_calibration_error(y, p), 4),
        "mean_predicted": round(float(p.mean()), 4),
        "accuracy_at_0.5": round(float(((p >= 0.5) == y).mean()), 4),
    }


def normal_ci_90(p: float, n: int) -> tuple:
    """Two-sided 90% normal-approximation interval for a mean probability."""
    p = max(0.0, min(1.0, float(p)))
    se = math.sqrt(max(0.0, p * (1.0 - p)) / max(1, int(n)))
    return round(max(0.0, p - Z_90 * se), 4), round(min(1.0, p + Z_90 * se), 4)


def entropy_bits(p: float) -> float:
    p = max(1e-9, min(1.0 - 1e-9, float(p)))
    return float(-(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p)))
