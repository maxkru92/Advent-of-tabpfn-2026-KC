#!/usr/bin/env python3
"""Metrics, calibration, deployment gate and ensemble selection for Door 03.

Extracted from ``autofit_pipeline.py``; the main script re-exports every symbol
for backward compatibility.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

SEED = 42
GATE_RULE = "deploy only if validation Brier < champion validation Brier AND validation PR-AUC > champion validation PR-AUC"


def expected_calibration_error(y_true: Any, prob: Any, n_bins: int = 10) -> float:
    """Equal-width Expected Calibration Error in [0, 1]."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(prob, dtype=float), 0.0, 1.0)
    if len(y) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for bin_id in range(n_bins):
        mask = bin_ids == bin_id
        if mask.any():
            ece += (mask.sum() / float(len(y))) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def compute_binary_metrics(
    y_true: Any,
    prob: Any,
    train_positive_rate: Optional[float] = None,
) -> Dict[str, Any]:
    """ROC-AUC, PR-AUC, Brier, Brier Skill Score, Log-Loss and ECE."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(prob, dtype=float), 1e-6, 1.0 - 1e-6)
    if len(y) == 0:
        raise ValueError("cannot compute metrics on an empty array")
    if len(np.unique(y)) < 2:
        roc_auc = 0.5
        pr_auc = float(np.mean(y))
    else:
        roc_auc = float(roc_auc_score(y, p))
        pr_auc = float(average_precision_score(y, p))
    brier = float(np.mean((y - p) ** 2))
    prevalence = float(train_positive_rate) if train_positive_rate is not None else float(np.mean(y))
    brier_clim = float(np.mean((y - prevalence) ** 2))
    bss = 1.0 - (brier / brier_clim) if brier_clim > 0 else 0.0
    ll = float(log_loss(y, p, labels=[0, 1]))
    ece = expected_calibration_error(y, p, n_bins=10)
    return {
        "n": int(len(y)),
        "positives": int(np.sum(y)),
        "positive_rate": round(float(np.mean(y)), 6),
        "roc_auc": round(roc_auc, 6),
        "pr_auc": round(pr_auc, 6),
        "brier": round(brier, 6),
        "brier_climatology": round(brier_clim, 6),
        "brier_skill_score": round(bss, 6),
        "log_loss": round(ll, 6),
        "ece": round(ece, 6),
    }


def evaluate_deployment_gate(
    candidate_validation: Dict[str, Any],
    champion_validation: Dict[str, Any],
) -> Dict[str, Any]:
    """OOS deployment gate: strict improvement in BOTH validation Brier and PR-AUC."""
    brier_delta = float(candidate_validation["brier"]) - float(champion_validation["brier"])
    pr_auc_delta = float(candidate_validation["pr_auc"]) - float(champion_validation["pr_auc"])
    passed = bool(brier_delta < 0.0 and pr_auc_delta > 0.0)
    return {
        "rule": GATE_RULE,
        "brier_delta": round(brier_delta, 6),
        "pr_auc_delta": round(pr_auc_delta, 6),
        "passed": passed,
    }


def select_decision_threshold(y_true: Any, prob: Any) -> float:
    """Pick the validation F1-maximising threshold (ties nearest 0.5)."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    uniq = np.unique(np.round(p, 6))
    if len(uniq) == 0:
        return 0.5
    candidates = np.unique(
        np.concatenate(([0.0], (uniq[:-1] + uniq[1:]) / 2.0, [1.0]))
    )
    best_f1 = -1.0
    best_thr = 0.5
    for thr in candidates:
        pred = (p >= thr).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp) / denom if denom else 0.0
        if f1 > best_f1 + 1e-12 or (
            abs(f1 - best_f1) <= 1e-12 and abs(float(thr) - 0.5) < abs(best_thr - 0.5)
        ):
            best_f1 = f1
            best_thr = float(thr)
    return float(round(best_thr, 4))


def top_feature_drivers(X_val: pd.DataFrame, y_val: Any, k: int = 5) -> List[Dict[str, Any]]:
    """Rank champion features by |Spearman rho| against validation target."""
    y = pd.Series(np.asarray(y_val, dtype=float), index=X_val.index)
    scored: List[Tuple[str, float]] = []
    for col in X_val.columns:
        series = pd.to_numeric(X_val[col], errors="coerce")
        if series.notna().sum() < 10:
            rho = 0.0
        else:
            value = series.corr(y, method="spearman")
            rho = 0.0 if pd.isna(value) else float(value)
        scored.append((col, rho))
    scored.sort(key=lambda item: (-abs(item[1]), item[0]))
    return [{"feature": name, "spearman_rho": round(rho, 4)} for name, rho in scored[:k]]


class GreedyEnsembleSelection:
    """Caruana greedy forward ensemble selection with replacement.

    Starts from an empty ensemble and adds, for ``n_iterations`` steps, the
    candidate member whose addition to the running (unweighted) average most
    reduces validation Brier score. Final weights are selection counts divided
    by ``n_iterations``. Selection uses held-out validation predictions only;
    test predictions are combined with the frozen weights after selection.
    """

    engine_name = "caruana_greedy_ensemble"
    display_name = "Caruana Greedy Forward Ensemble (20 iterations)"

    def __init__(
        self,
        member_names: Sequence[str],
        n_iterations: int = 20,
        with_replacement: bool = True,
        seed: int = SEED,
    ):
        if n_iterations <= 0:
            raise ValueError("n_iterations must be positive")
        self.member_names = list(member_names)
        self.n_iterations = int(n_iterations)
        self.with_replacement = bool(with_replacement)
        self.seed = seed
        self.counts: Dict[str, int] = {name: 0 for name in self.member_names}
        self.weights: Dict[str, float] = {name: 0.0 for name in self.member_names}
        self.selection_trace: List[Dict[str, Any]] = []
        self.member_validation_brier: Dict[str, float] = {}

    def fit(self, member_validation: Dict[str, np.ndarray], y_validation: Any) -> "GreedyEnsembleSelection":
        missing = [name for name in self.member_names if name not in member_validation]
        if missing:
            raise ValueError("missing validation predictions for members: %s" % missing)
        y = np.asarray(y_validation, dtype=int)
        n = len(y)
        if n == 0:
            raise ValueError("cannot select an ensemble on empty validation data")
        preds = {name: np.clip(np.asarray(member_validation[name], dtype=float), 0.0, 1.0) for name in self.member_names}
        if any(len(p) != n for p in preds.values()):
            raise ValueError("member validation predictions must match validation length")
        self.member_validation_brier = {
            name: round(float(np.mean((y - preds[name]) ** 2)), 6) for name in self.member_names
        }
        self.counts = {name: 0 for name in self.member_names}
        running = np.zeros(n, dtype=float)
        selected_so_far = 0
        available = list(self.member_names)
        trace: List[Dict[str, Any]] = []
        for iteration in range(1, self.n_iterations + 1):
            best_name = None
            best_brier = float("inf")
            for name in available:
                candidate = (running + preds[name]) / float(selected_so_far + 1)
                brier = float(np.mean((y - candidate) ** 2))
                if brier < best_brier - 1e-12:
                    best_name, best_brier = name, brier
            if best_name is None:
                raise RuntimeError("greedy ensemble selection failed to pick a member")
            running = running + preds[best_name]
            selected_so_far += 1
            self.counts[best_name] += 1
            trace.append(
                {
                    "iteration": iteration,
                    "selected_member": best_name,
                    "running_val_brier": round(best_brier, 6),
                }
            )
            if not self.with_replacement:
                available.remove(best_name)
                if not available:
                    break
        steps = max(1, selected_so_far)
        self.weights = {name: round(self.counts[name] / float(steps), 6) for name in self.member_names}
        self.selection_trace = trace
        return self

    def predict(self, member_predictions: Dict[str, np.ndarray]) -> np.ndarray:
        steps = max(1, sum(self.counts.values()))
        total: Optional[np.ndarray] = None
        for name in self.member_names:
            count = self.counts.get(name, 0)
            if count == 0:
                continue
            if name not in member_predictions:
                raise ValueError("missing predictions for selected member: %s" % name)
            contribution = count * np.asarray(member_predictions[name], dtype=float)
            total = contribution if total is None else total + contribution
        if total is None:
            raise RuntimeError("ensemble has no selected members")
        return np.clip(total / float(steps), 1e-6, 1.0 - 1e-6)

    def predict_proba(self, member_predictions: Dict[str, np.ndarray]) -> np.ndarray:
        """Alias returning 1-D positive-class probabilities."""
        return self.predict(member_predictions)


__all__ = [
    "SEED",
    "GATE_RULE",
    "expected_calibration_error",
    "compute_binary_metrics",
    "evaluate_deployment_gate",
    "select_decision_threshold",
    "top_feature_drivers",
    "GreedyEnsembleSelection",
]
