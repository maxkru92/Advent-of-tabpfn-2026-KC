#!/usr/bin/env python3
"""Evaluation, gate-block, timing and gain-capture helpers for Door 08.

Extracted from ``benchmark_thinking.py``; the main script re-exports every
symbol for backward compatibility.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

try:  # package mode
    from .adaptive_thinking_gate import GatePolicy, policy_to_dict
    from .data import HORIZONS, classification_metrics
except ImportError:  # direct script mode
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from adaptive_thinking_gate import GatePolicy, policy_to_dict  # type: ignore
    from data import HORIZONS, classification_metrics  # type: ignore

LATENCY_BUDGET_MS = 200.0


def _gain_capture(
    brier_off: float,
    brier_on: float,
    brier_hybrid: float,
    routed_share: float,
    target_capture: float = 0.90,
    target_share: float = 0.25,
) -> Dict[str, Any]:
    gain_on = float(brier_off) - float(brier_on)
    gain_hybrid = float(brier_off) - float(brier_hybrid)
    capture = (gain_hybrid / gain_on) if gain_on > 1e-12 else None
    return {
        "brier_gain_thinking_on_vs_off": round(gain_on, 6),
        "brier_gain_hybrid_vs_off": round(gain_hybrid, 6),
        "capture_ratio": round(float(capture), 4) if capture is not None else None,
        "capture_target_ratio": float(target_capture),
        "capture_target_met": bool(capture is not None and capture >= target_capture),
        "routed_share": round(float(routed_share), 6),
        "extra_latency_target_share": float(target_share),
        "routed_share_target_met": bool(float(routed_share) <= target_share + 1e-9),
        "note": (
            "Positive Brier gain means lower Brier than Thinking OFF. capture_ratio is "
            "None when Thinking ON has no positive pooled gain on that split."
        ),
    }


def _evaluate_all_variants(
    frames_and_probs: Dict[str, Dict[str, Tuple[pd.DataFrame, np.ndarray]]],
    climatology: float,
) -> Dict[str, Any]:
    """Build pooled + per-horizon metric tables for each split."""
    pooled: Dict[str, Any] = {}
    by_horizon: Dict[str, Any] = {}
    for split_name, variants in frames_and_probs.items():
        frame = next(iter(variants.values()))[0]
        pooled[split_name] = {
            variant: classification_metrics(p, frame["target"], climatology)
            for variant, (_f, p) in variants.items()
        }
        by_horizon[split_name] = {}
        for key in HORIZONS:
            mask = frame["horizon_key"].to_numpy() == key
            by_horizon[split_name][key] = {
                variant: classification_metrics(p[mask], frame["target"].to_numpy()[mask], climatology)
                for variant, (_f, p) in variants.items()
            }
            brier_off = by_horizon[split_name][key]["thinking_off"]["brier"]
            by_horizon[split_name][key]["delta_brier_positive_better"] = {
                "thinking_on": round(brier_off - by_horizon[split_name][key]["thinking_on"]["brier"], 6),
                "hybrid": round(brier_off - by_horizon[split_name][key]["hybrid"]["brier"], 6),
            }
    return {"pooled": pooled, "by_horizon": by_horizon}


def _build_gate_block(
    metrics_block: Dict[str, Any],
    policy: GatePolicy,
    tuning_info: Dict[str, Any],
    validation: pd.DataFrame,
    test: pd.DataFrame,
    mask_val: np.ndarray,
    mask_test: np.ndarray,
    share_val: float,
    share_test: float,
) -> Dict[str, Any]:
    pooled_val = metrics_block["pooled"]["validation"]
    pooled_test = metrics_block["pooled"]["test"]
    share_by_horizon_test: Dict[str, float] = {}
    share_by_horizon_val: Dict[str, float] = {}
    for key in HORIZONS:
        m_test = test["horizon_key"].to_numpy() == key
        m_val = validation["horizon_key"].to_numpy() == key
        share_by_horizon_test[key] = (
            round(float(mask_test[m_test].mean()), 6) if bool(m_test.any()) else 0.0
        )
        share_by_horizon_val[key] = (
            round(float(mask_val[m_val].mean()), 6) if bool(m_val.any()) else 0.0
        )
    return {
        "policy": policy_to_dict(policy),
        "tuning": tuning_info,
        "validation": {
            "routed_on_rows": int(mask_val.sum()),
            "routed_share": round(float(share_val), 6),
            "routed_share_by_horizon": share_by_horizon_val,
            "brier_off": pooled_val["thinking_off"]["brier"],
            "brier_on": pooled_val["thinking_on"]["brier"],
            "brier_hybrid": pooled_val["hybrid"]["brier"],
        },
        "test": {
            "routed_on_rows": int(mask_test.sum()),
            "routed_share": round(float(share_test), 6),
            "routed_share_by_horizon": share_by_horizon_test,
            "brier_off": pooled_test["thinking_off"]["brier"],
            "brier_on": pooled_test["thinking_on"]["brier"],
            "brier_hybrid": pooled_test["hybrid"]["brier"],
        },
        "gain_capture": {
            "validation": _gain_capture(
                pooled_val["thinking_off"]["brier"],
                pooled_val["thinking_on"]["brier"],
                pooled_val["hybrid"]["brier"],
                share_val,
            ),
            "test": _gain_capture(
                pooled_test["thinking_off"]["brier"],
                pooled_test["thinking_on"]["brier"],
                pooled_test["hybrid"]["brier"],
                share_test,
            ),
        },
        "delta_brier_by_horizon": {
            split: {
                key: metrics_block["by_horizon"][split][key]["delta_brier_positive_better"]
                for key in HORIZONS
            }
            for split in ("validation", "test")
        },
    }


def _ms_per_test_row(timing: Dict[str, Any], n_test: int) -> float:
    if n_test <= 0:
        return float("nan")
    return round(
        (
            float(timing.get("fit_seconds", 0.0))
            + float(timing.get("predict_seconds", {}).get("validation", 0.0))
            + float(timing.get("predict_seconds", {}).get("test", 0.0))
        )
        / float(n_test)
        * 1000.0,
        4,
    )


def _build_timing_block(
    stage_timings: Dict[str, Dict[str, Any]],
    selected_effort: str,
    share_test: float,
    n_test: int,
    usage_before: Optional[Dict[str, Any]],
    usage_after: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    variants: Dict[str, Any] = {}
    for key, timing in stage_timings.items():
        entry = dict(timing)
        entry["wall_ms_per_test_row"] = _ms_per_test_row(timing, n_test)
        variants[key] = entry
    on_timing = stage_timings["thinking_on_%s" % selected_effort]
    off_timing = stage_timings["thinking_off"]
    off_ms = _ms_per_test_row(off_timing, n_test)
    on_ms = _ms_per_test_row(on_timing, n_test)
    on_predict_row_ms = (
        float(on_timing.get("predict_seconds", {}).get("test", 0.0)) / float(n_test) * 1000.0
    )
    hybrid_ms = round(off_ms + float(share_test) * on_predict_row_ms, 4)
    pareto_x = {
        "thinking_off": {
            "wall_ms_per_test_row": off_ms,
            "formula": "(fit_seconds + predict_seconds validation + predict_seconds test) / n_test_rows * 1000",
        },
        "thinking_on": {
            "wall_ms_per_test_row": on_ms,
            "thinking_effort": selected_effort,
            "formula": "(fit_seconds + predict_seconds validation + predict_seconds test) / n_test_rows * 1000",
        },
        "hybrid": {
            "wall_ms_per_test_row": hybrid_ms,
            "routed_share_test": round(float(share_test), 6),
            "formula": "off_wall_ms_per_test_row + routed_share_test * (on predict_seconds test / n_test_rows * 1000)",
        },
    }
    return {
        "door": "door-08-tabpfn4-thinking",
        "mode": "live",
        "live_tabpfn_used": True,
        "note": (
            "Wall-clock latency/timing and API quota usage live strictly here so that "
            "results/metrics.json and the Pareto chart are deterministic given the results files."
        ),
        "selected_thinking_effort": selected_effort,
        "variants": variants,
        "pareto_x": pareto_x,
        "api_usage": {"before": usage_before, "after": usage_after},
        "latency_budget_ms": LATENCY_BUDGET_MS,
    }


def _make_limitations(result: Dict[str, Any], live: bool) -> List[str]:
    test_brier = result["metrics"]["pooled"]["test"]
    val_brier = result["metrics"]["pooled"]["validation"]
    gate = result["gate"]
    capture_test = gate["gain_capture"]["test"]
    enabled = gate["policy"]["enabled_horizons"]
    off_bss = test_brier["thinking_off"]["bss"]
    on_bss = test_brier["thinking_on"]["bss"]
    hyb_bss = test_brier["hybrid"]["bss"]
    delta_test = gate["delta_brier_by_horizon"]["test"]
    delta_val = gate["delta_brier_by_horizon"]["validation"]
    ablation = result["ablation_nan_handling"]
    delta_ab = ablation["test_brier_delta_vs_native"]
    boot = result["cluster_bootstrap"]["pooled"]
    ci_off = boot["variants"]["thinking_off"]["brier"]
    ci_on = boot["variants"]["thinking_on"]["brier"]
    sel = result["meta"].get("thinking_effort_selected")
    if live:
        notes = [
            "Live TabPFN-4 API run (model_path='v4_default', hosted tabpfn-client) on the official chronological splits. Thinking ON was fitted as a pooled multi-context model with group_col='context', group_time_col='row_order' and thinking_metric='log_loss' (no fit_with_cache, sample_weight or time_col).",
            "Thinking effort %s was selected on validation only (lowest pooled validation Brier; tie-break lower log loss, then micro before mini); test metrics for every evaluated effort are reported in thinking_effort_sweep. The medium effort was skipped because estimate_cost quoted 2,966,400 quota units (> door cap)."
            % (sel or "n/a"),
            "Test-period label drift is large: test positive rate %.3f vs train %.3f, so test Brier Skill Scores against the train climatology are OFF %.3f, ON %.3f, Hybrid %.3f."
            % (
                result["dataset"]["splits"]["test"]["positive_rate"],
                result["dataset"]["splits"]["train"]["positive_rate"],
                off_bss,
                on_bss,
                hyb_bss,
            ),
            "Gate policy is derived only from validation per-horizon Brier (ON enabled iff validation Brier ON < OFF): enabled horizons %s; routed share validation %.1f%%, test %.1f%%. Test capture ratio is %s (the old 0.90 gain-capture target is %s); per-horizon test delta Brier (OFF-ON): 0dte %+.4f, short_swing %+.4f, swing %+.4f."
            % (
                enabled,
                100.0 * gate["validation"]["routed_share"],
                100.0 * gate["test"]["routed_share"],
                ("%.1f%%" % (100.0 * capture_test["capture_ratio"])) if capture_test["capture_ratio"] is not None else "null",
                "met" if capture_test["capture_target_met"] else "not met",
                delta_test["0dte"]["thinking_on"],
                delta_test["short_swing"]["thinking_on"],
                delta_test["swing"]["thinking_on"],
            ),
            "Validation per-horizon Brier ON vs OFF: 0dte %.4f vs %.4f, short_swing %.4f vs %.4f, swing %.4f vs %.4f (delta ON-OFF: 0dte %+.4f, short_swing %+.4f, swing %+.4f). Any test reversal is reported as drift, not as a reason to tune on test."
            % (
                result["metrics"]["by_horizon"]["validation"]["0dte"]["thinking_on"]["brier"],
                result["metrics"]["by_horizon"]["validation"]["0dte"]["thinking_off"]["brier"],
                result["metrics"]["by_horizon"]["validation"]["short_swing"]["thinking_on"]["brier"],
                result["metrics"]["by_horizon"]["validation"]["short_swing"]["thinking_off"]["brier"],
                result["metrics"]["by_horizon"]["validation"]["swing"]["thinking_on"]["brier"],
                result["metrics"]["by_horizon"]["validation"]["swing"]["thinking_off"]["brier"],
                delta_val["0dte"]["thinking_on"],
                delta_val["short_swing"]["thinking_on"],
                delta_val["swing"]["thinking_on"],
            ),
            "Wall-clock timings, fit/predict seconds and API usage live only in results/timing.json; results/metrics.json has no wall-clock fields, and the Pareto chart is deterministic given results/metrics.json plus results/timing.json.",
            "Cluster-bootstrap test CIs over (horizon_key, row_order) blocks (1,000 replicates, 648 rows, 216 clusters; ES/SPX/SPY at the same row_order move together): Thinking OFF Brier 95%% CI [%.4f, %.4f], Thinking ON [%.4f, %.4f]; intervals are wide on this small test slice."
            % (ci_off["ci95_low"], ci_off["ci95_high"], ci_on["ci95_low"], ci_on["ci95_high"]),
            "Ablation test Brier deltas vs native-NaN 26 features: Active-13 %+.4f, median-imputed keep_empty_features=True %+.4f (positive = worse than native NaN). The 12 structurally all-NaN columns plus us10y (all-NaN in train) carry little or no train signal."
            % (delta_ab["active_13_minus_native"], delta_ab["imputed_minus_native"]),
        ]
    else:
        notes = [
            "Offline-demo numbers come from scikit-learn surrogates, not from the live TabPFN-4 API; live mode is implemented separately (--live) and was not used for these numbers.",
            "Test-period label drift is large: test positive rate %.3f vs train %.3f, so Brier Skill Scores against the train climatology are OFF %.3f, ON %.3f, Hybrid %.3f."
            % (
                result["dataset"]["splits"]["test"]["positive_rate"],
                result["dataset"]["splits"]["train"]["positive_rate"],
                off_bss,
                on_bss,
                hyb_bss,
            ),
            "Gate policy is derived only from validation per-horizon Brier (ON enabled iff validation Brier ON < OFF): enabled horizons %s; routed share validation %.1f%%, test %.1f%%. Test capture ratio is %s (the old 0.90 gain-capture target is %s); per-horizon test delta Brier (OFF-ON): 0dte %+.4f, short_swing %+.4f, swing %+.4f."
            % (
                enabled,
                100.0 * gate["validation"]["routed_share"],
                100.0 * gate["test"]["routed_share"],
                ("%.1f%%" % (100.0 * capture_test["capture_ratio"])) if capture_test["capture_ratio"] is not None else "null",
                "met" if capture_test["capture_target_met"] else "not met",
                delta_test["0dte"]["thinking_on"],
                delta_test["short_swing"]["thinking_on"],
                delta_test["swing"]["thinking_on"],
            ),
            "Cluster-bootstrap test CIs over (horizon_key, row_order) blocks (1,000 replicates; 648 rows, 216 clusters): Thinking OFF Brier 95%% CI [%.4f, %.4f], Thinking ON [%.4f, %.4f]; intervals are wide on this small test slice."
            % (ci_off["ci95_low"], ci_off["ci95_high"], ci_on["ci95_low"], ci_on["ci95_high"]),
            "Ablation test Brier deltas vs native-NaN 26 features (HistGradientBoosting): Active-13 %+.4f, median-imputed keep_empty_features=True %+.4f."
            % (delta_ab["active_13_minus_native"], delta_ab["imputed_minus_native"]),
            "Offline latency is not stored in metrics.json; wall-clock timings belong only in results/timing.json for live runs.",
        ]
    return notes

__all__ = [
    "LATENCY_BUDGET_MS",
    "_gain_capture",
    "_evaluate_all_variants",
    "_build_gate_block",
    "_ms_per_test_row",
    "_build_timing_block",
    "_make_limitations",
]
