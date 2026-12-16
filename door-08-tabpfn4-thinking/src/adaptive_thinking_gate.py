"""Adaptive Thinking Gate for Door 08.

Policy (pre-registered):
    use Thinking ON iff
        (horizon == "0dte" and |p_off - 0.5| < uncertainty_margin)
        OR effective_missingness_rate > missingness_threshold

The uncertainty margin is tuned on the official VALIDATION split only, inside a
pre-registered routed-share band around the ~25% extra-latency target. The test
split is never used to choose thresholds.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import brier_score_loss

DEFAULT_UNCERTAINTY_MARGIN = 0.12
DEFAULT_MISSINGNESS_THRESHOLD = 0.20
DEFAULT_UNCERTAIN_HORIZON = "0dte"
DEFAULT_SHARE_MIN = 0.20
DEFAULT_SHARE_MAX = 0.30
DEFAULT_SHARE_TARGET = 0.25
DEFAULT_MARGIN_GRID = tuple(round(0.01 * i, 2) for i in range(1, 31))  # 0.01 .. 0.30


@dataclass(frozen=True)
class GatePolicy:
    """Thresholds of the adaptive thinking gate."""

    uncertainty_margin: float = DEFAULT_UNCERTAINTY_MARGIN
    missingness_threshold: float = DEFAULT_MISSINGNESS_THRESHOLD
    uncertain_horizon: str = DEFAULT_UNCERTAIN_HORIZON
    share_band_min: float = DEFAULT_SHARE_MIN
    share_band_max: float = DEFAULT_SHARE_MAX
    share_target: float = DEFAULT_SHARE_TARGET


def should_use_thinking(
    horizon: str,
    p_off: float,
    missingness_rate: float,
    policy: Optional[GatePolicy] = None,
) -> bool:
    """Return True if a tick should escalate from Thinking OFF to Thinking ON.

    Conditions (strict inequalities, OR):
      * ``horizon == policy.uncertain_horizon`` and ``|p_off - 0.5| < uncertainty_margin``
      * effective feature missingness rate ``> missingness_threshold``
    """
    pol = policy or GatePolicy()
    p = float(p_off)
    if not np.isfinite(p):
        raise ValueError("p_off must be finite")
    missing = float(missingness_rate)
    if not np.isfinite(missing):
        raise ValueError("missingness_rate must be finite")
    uncertain = (str(horizon) == pol.uncertain_horizon) and (abs(p - 0.5) < float(pol.uncertainty_margin))
    high_missingness = missing > float(pol.missingness_threshold)
    return bool(uncertain or high_missingness)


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


def tune_gate_on_validation(
    horizons_val: Iterable[str],
    p_off_val: Iterable[float],
    p_on_val: Iterable[float],
    y_val: Iterable[int],
    missingness_val: Iterable[float],
    margin_grid: Sequence[float] = DEFAULT_MARGIN_GRID,
    missingness_threshold: float = DEFAULT_MISSINGNESS_THRESHOLD,
    share_band_min: float = DEFAULT_SHARE_MIN,
    share_band_max: float = DEFAULT_SHARE_MAX,
    share_target: float = DEFAULT_SHARE_TARGET,
) -> Tuple[GatePolicy, Dict[str, object]]:
    """Tune ``uncertainty_margin`` on validation only.

    Selection rule (pre-registered): among margins whose validation routed-ON
    share lies in ``[share_band_min, share_band_max]``, pick the one with the
    lowest validation Brier score (ties: closest to ``share_target``, then the
    smaller margin). If no candidate falls inside the band, pick the candidate
    whose share is closest to ``share_target``.
    """
    h = [str(x) for x in horizons_val]
    off = np.asarray(list(p_off_val), dtype=float)
    on = np.asarray(list(p_on_val), dtype=float)
    y = np.asarray(list(y_val), dtype=int)
    miss = np.asarray(list(missingness_val), dtype=float)
    budgets: List[Dict[str, object]] = []
    for margin in margin_grid:
        pol = GatePolicy(
            uncertainty_margin=round(float(margin), 4),
            missingness_threshold=float(missingness_threshold),
            share_band_min=float(share_band_min),
            share_band_max=float(share_band_max),
            share_target=float(share_target),
        )
        probs, mask, share = route_predictions(h, off, on, miss, pol)
        budgets.append(
            {
                "uncertainty_margin": pol.uncertainty_margin,
                "routed_share": round(share, 6),
                "validation_brier": round(float(brier_score_loss(y, probs)), 6),
            }
        )
    in_band = [
        row for row in budgets if share_band_min <= float(row["routed_share"]) <= share_band_max
    ]
    if in_band:
        chosen = min(
            in_band,
            key=lambda row: (
                float(row["validation_brier"]),
                abs(float(row["routed_share"]) - float(share_target)),
                float(row["uncertainty_margin"]),
            ),
        )
        reason = "lowest validation Brier inside routed-share band"
    else:
        chosen = min(
            budgets,
            key=lambda row: (
                abs(float(row["routed_share"]) - float(share_target)),
                float(row["validation_brier"]),
                float(row["uncertainty_margin"]),
            ),
        )
        reason = "no candidate inside share band; closest to target share"
    policy = GatePolicy(
        uncertainty_margin=float(chosen["uncertainty_margin"]),
        missingness_threshold=float(missingness_threshold),
        share_band_min=float(share_band_min),
        share_band_max=float(share_band_max),
        share_target=float(share_target),
    )
    info: Dict[str, object] = {
        "selection_rule": reason,
        "share_band": [float(share_band_min), float(share_band_max)],
        "share_target": float(share_target),
        "missingness_threshold": float(missingness_threshold),
        "uncertain_horizon": policy.uncertain_horizon,
        "margin_grid_size": len(budgets),
        "chosen": dict(chosen),
        "candidates_in_band": len(in_band),
        "search": budgets,
    }
    return policy, info


def policy_to_dict(policy: GatePolicy) -> Dict[str, object]:
    return {
        "uncertainty_margin": float(policy.uncertainty_margin),
        "missingness_threshold": float(policy.missingness_threshold),
        "uncertain_horizon": policy.uncertain_horizon,
        "share_band": [float(policy.share_band_min), float(policy.share_band_max)],
        "share_target": float(policy.share_target),
    }
