"""Validation-derived Adaptive Thinking Gate for Door 08.

Policy (learned on the official VALIDATION split only):
    Thinking ON is enabled for a horizon iff that horizon's validation Brier
    score with Thinking ON is strictly lower than with Thinking OFF:
        enabled_horizons = {h : Brier_val(ON, h) < Brier_val(OFF, h)}

The test split is never used to choose horizons, thresholds or effort levels.
Horizons where Thinking ON does not beat Thinking OFF on validation stay on
the fast Thinking OFF path (for example noisy 0dte windows in this benchmark).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import brier_score_loss

MIN_VALIDATION_BRIER_GAIN = 0.0


@dataclass(frozen=True)
class GatePolicy:
    """Validation-selected list of horizons routed to Thinking ON."""

    enabled_horizons: Tuple[str, ...] = ()
    min_validation_brier_gain: float = MIN_VALIDATION_BRIER_GAIN


def should_use_thinking(
    horizon: str,
    p_off: Optional[float] = None,
    missingness_rate: Optional[float] = None,
    policy: Optional[GatePolicy] = None,
) -> bool:
    """Return True iff ``horizon`` is enabled in the validation-derived policy.

    ``p_off`` and ``missingness_rate`` are accepted for call-site compatibility
    with the earlier adaptive gate; the final policy is purely horizon-based,
    derived from validation Brier (no test-set or probability-threshold tuning).
    """
    pol = policy or GatePolicy()
    if p_off is not None and not np.isfinite(float(p_off)):
        raise ValueError("p_off must be finite")
    if missingness_rate is not None and not np.isfinite(float(missingness_rate)):
        raise ValueError("missingness_rate must be finite")
    return str(horizon) in tuple(pol.enabled_horizons)


def route_predictions(
    horizons: Iterable[str],
    p_off: Iterable[float],
    p_on: Iterable[float],
    missingness: Iterable[float],
    policy: Optional[GatePolicy] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Return (hybrid probabilities, routed-ON mask, routed-ON share)."""
    pol = policy or GatePolicy()
    h = [str(x) for x in horizons]
    off = np.asarray(list(p_off), dtype=float)
    on = np.asarray(list(p_on), dtype=float)
    miss = np.asarray(list(missingness), dtype=float)
    if not (len(h) == len(off) == len(on) == len(miss)):
        raise ValueError("horizons, probabilities and missingness must have equal length")
    mask = np.array(
        [should_use_thinking(hz, po, ms, pol) for hz, po, ms in zip(h, off, miss)],
        dtype=bool,
    )
    hybrid = np.where(mask, on, off)
    share = float(mask.mean()) if len(mask) else 0.0
    return hybrid, mask, share


def derive_gate_on_validation(
    horizons_val: Iterable[str],
    p_off_val: Iterable[float],
    p_on_val: Iterable[float],
    y_val: Iterable[int],
    min_gain: float = MIN_VALIDATION_BRIER_GAIN,
) -> Tuple[GatePolicy, Dict[str, object]]:
    """Learn enabled horizons from validation Brier only.

    For every horizon present in validation, Thinking ON is enabled iff
    ``Brier_val(OFF) - Brier_val(ON) > min_gain`` (strict).
    """
    h = np.asarray([str(x) for x in horizons_val])
    off = np.asarray(list(p_off_val), dtype=float)
    on = np.asarray(list(p_on_val), dtype=float)
    y = np.asarray(list(y_val), dtype=int)
    if not (len(h) == len(off) == len(on) == len(y)):
        raise ValueError("horizons, probabilities and targets must have equal length")
    if len(h) == 0:
        raise ValueError("validation split is empty")
    per_horizon: Dict[str, Dict[str, object]] = {}
    for horizon in sorted(set(h.tolist())):
        mask = h == horizon
        n_rows = int(mask.sum())
        brier_off = float(brier_score_loss(y[mask], np.clip(off[mask], 1e-6, 1.0 - 1e-6)))
        brier_on = float(brier_score_loss(y[mask], np.clip(on[mask], 1e-6, 1.0 - 1e-6)))
        delta = brier_off - brier_on  # positive => Thinking ON better
        per_horizon[horizon] = {
            "n_rows": n_rows,
            "positive_rate": round(float(y[mask].mean()), 6),
            "validation_brier_off": round(brier_off, 6),
            "validation_brier_on": round(brier_on, 6),
            "validation_delta_brier_off_minus_on": round(delta, 6),
            "enabled": bool(delta > float(min_gain)),
        }
    enabled = tuple(sorted(hz for hz, row in per_horizon.items() if row["enabled"]))
    disabled = tuple(sorted(hz for hz, row in per_horizon.items() if not row["enabled"]))
    policy = GatePolicy(
        enabled_horizons=enabled,
        min_validation_brier_gain=float(min_gain),
    )
    info: Dict[str, object] = {
        "selection_rule": (
            "For each horizon independently: Thinking ON is enabled iff validation "
            "Brier(ON) - Brier(OFF) < -min_gain (strict); the test split is never used."
        ),
        "min_validation_brier_gain": float(min_gain),
        "horizons": per_horizon,
        "enabled_horizons": list(enabled),
        "disabled_horizons": list(disabled),
        "validation_pooled_brier_off": round(
            float(brier_score_loss(y, np.clip(off, 1e-6, 1.0 - 1e-6))), 6
        ),
        "validation_pooled_brier_on": round(
            float(brier_score_loss(y, np.clip(on, 1e-6, 1.0 - 1e-6))), 6
        ),
    }
    return policy, info


def policy_to_dict(policy: GatePolicy) -> Dict[str, object]:
    return {
        "enabled_horizons": list(policy.enabled_horizons),
        "min_validation_brier_gain": float(policy.min_validation_brier_gain),
        "rule": (
            "Thinking ON iff horizon in validation-selected enabled_horizons "
            "(validation Brier ON < validation Brier OFF); all other horizons stay OFF."
        ),
    }
