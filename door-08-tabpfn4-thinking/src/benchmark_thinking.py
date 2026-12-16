#!/usr/bin/env python3
"""Door 08 — TabPFN-4 Thinking benchmark (dual-mode, live-first).

Modes
-----
``--live``
    Genuine hosted TabPFN-4 run through ``tabpfn-client >= 0.11.2``
    (``model_path="v4_default"``), authenticated from the repo-root ``.env``
    (``TABPFN_TOKEN`` or ``TABPFN_API_KEY`` via python-dotenv). Compares
    Thinking OFF against pooled multi-context Thinking ON (``group_col="context"``,
    ``group_time_col="row_order"``, ``thinking_metric="log_loss"``; efforts
    ``micro`` and ``mini``; never ``fit_with_cache``, ``sample_weight`` or
    ``time_col`` in thinking mode). Writes live numbers to ``results/metrics.json``
    (deterministic, no wall-clock fields, no raw probability arrays) and
    wall-clock timings / API usage to ``results/timing.json``.

``--offline-demo`` (default)
    Deterministic, seeded, dependency-light scikit-learn surrogate benchmark on
    the official splits (~8 s, no credentials). Clearly labelled offline demo,
    never presented as live TabPFN-4 API results. If ``results/metrics.json``
    already holds live results, the offline run is redirected to
    ``results/metrics_offline_demo.json`` so live artifacts are never clobbered.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:  # package mode (python -m src.benchmark_thinking)
    from .adaptive_thinking_gate import (
        GatePolicy,
        derive_gate_on_validation,
        policy_to_dict,
        route_predictions,
    )
    from .data import (
        DATASET_PATH,
        DATASET_REL,
        DOOR_DIR,
        EPS,
        HORIZONS,
        SEED,
        active_missingness_features,
        classification_metrics,
        cluster_bootstrap_metrics,
        dataset_summary,
        effective_missingness,
        feature_columns,
        load_dataset,
        raw_missingness,
        split_frames,
        structural_all_nan_features,
        train_active_features,
    )
    from .tabpfn_adapter import LiveTabPFNRunner, LiveTabPFNUnavailable
except ImportError:  # direct script mode (python src/benchmark_thinking.py)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from adaptive_thinking_gate import (  # type: ignore
        GatePolicy,
        derive_gate_on_validation,
        policy_to_dict,
        route_predictions,
    )
    from data import (  # type: ignore
        DATASET_PATH,
        DATASET_REL,
        DOOR_DIR,
        EPS,
        HORIZONS,
        SEED,
        active_missingness_features,
        classification_metrics,
        cluster_bootstrap_metrics,
        dataset_summary,
        effective_missingness,
        feature_columns,
        load_dataset,
        raw_missingness,
        split_frames,
        structural_all_nan_features,
        train_active_features,
    )
    from tabpfn_adapter import LiveTabPFNRunner, LiveTabPFNUnavailable  # type: ignore

warnings.filterwarnings("ignore")

RESULTS_DIR = DOOR_DIR / "results"
DEFAULT_METRICS_PATH = RESULTS_DIR / "metrics.json"
DEFAULT_TIMING_PATH = RESULTS_DIR / "timing.json"
DEFAULT_CACHE_PATH = RESULTS_DIR / "live_cache.json"
LATENCY_BUDGET_MS = 200.0
N_BOOTSTRAP = 1000
THINKING_EFFORTS = ("micro", "mini")
GROUP_COLUMNS = ("context", "row_order")
SKIPPED_EFFORTS = {
    "medium": (
        "Skipped: estimate_cost quoted 2,966,400 quota units for thinking_fit "
        "(3042x26), above the 1,600,000 door quota cap; micro and mini were run live."
    )
}

OFFLINE_MODELS: Dict[str, Dict[str, Any]] = {
    "thinking_off": {
        "display_name": "TabPFN-4 Thinking OFF · offline demo",
        "engine": "logistic_regression_surrogate",
        "hyperparameters": {
            "imputer": "median (fit on train)",
            "scaler": "standard (fit on train)",
            "C": 0.1,
            "max_iter": 1000,
            "random_state": SEED,
        },
        "compute_note": "Fast linear path: median imputation + logistic regression.",
    },
    "thinking_on": {
        "display_name": "TabPFN-4 Thinking ON · offline demo",
        "engine": "soft_voting_ensemble_surrogate",
        "hyperparameters": {
            "members": [
                "HistGradientBoostingClassifier(native NaN, max_iter=100, max_leaf_nodes=15, lr=0.05, min_samples_leaf=30, l2=5.0)",
                "Pipeline(median imputer, ExtraTreesClassifier(n_estimators=300, min_samples_leaf=8, max_depth=8))",
                "Pipeline(median imputer, RandomForestClassifier(n_estimators=300, min_samples_leaf=8, max_depth=8))",
            ],
            "voting": "soft (equal weights)",
            "random_state": SEED,
        },
        "compute_note": "Heavier nonlinear ensemble; HGB branch consumes native NaNs.",
    },
    "hybrid": {
        "display_name": "Adaptive KC Hybrid Gate · offline demo",
        "engine": "gate(thinking_off -> thinking_on)",
        "hyperparameters": {
            "rule": "ON iff horizon in validation-selected enabled_horizons",
            "selection": "validation split only",
        },
    },
}


def _live_models(selected_effort: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    effort_label = (" · effort=%s" % selected_effort) if selected_effort else ""
    return {
        "thinking_off": {
            "display_name": "TabPFN-4 Thinking OFF · live API",
            "engine": "tabpfn_client(TabPFNClassifier, model_path='v4_default', thinking=False)",
        },
        "thinking_on": {
            "display_name": "TabPFN-4 Thinking ON%s · live API" % effort_label,
            "engine": (
                "tabpfn_client(TabPFNClassifier, model_path='v4_default', thinking_mode=True, "
                "thinking_effort='%s', thinking_metric='log_loss', group_col='context', "
                "group_time_col='row_order')" % (selected_effort or "micro")
            ),
        },
        "hybrid": {
            "display_name": "Adaptive KC Hybrid Gate · live API",
            "engine": "gate(live thinking_off -> live thinking_on on validation-selected horizons)",
        },
    }


# ---------------------------------------------------------------------------
# Offline surrogate estimators & ablation
# ---------------------------------------------------------------------------


def build_offline_estimators() -> Tuple[Any, Any]:
    """Return (Thinking OFF estimator, Thinking ON estimator) with fixed seeds."""
    off = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(C=0.1, max_iter=1000, random_state=SEED)),
        ]
    )
    on = VotingClassifier(
        [
            (
                "hgb_native_nan",
                HistGradientBoostingClassifier(**_hgb_params()),
            ),
            (
                "extra_trees",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        (
                            "model",
                            ExtraTreesClassifier(
                                n_estimators=300,
                                min_samples_leaf=8,
                                max_depth=8,
                                random_state=SEED,
                                n_jobs=1,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "random_forest",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        (
                            "model",
                            RandomForestClassifier(
                                n_estimators=300,
                                min_samples_leaf=8,
                                max_depth=8,
                                random_state=SEED,
                                n_jobs=1,
                            ),
                        ),
                    ]
                ),
            ),
        ],
        voting="soft",
    )
    return off, on


def _positive_proba(estimator: Any, features_frame: pd.DataFrame) -> np.ndarray:
    proba = np.asarray(estimator.predict_proba(features_frame), dtype=float)
    if proba.ndim != 2 or proba.shape[1] < 2:
        raise ValueError("estimator returned unexpected predict_proba shape")
    return proba[:, 1]


def _hgb_params() -> Dict[str, Any]:
    return {
        "max_iter": 100,
        "max_leaf_nodes": 15,
        "learning_rate": 0.05,
        "min_samples_leaf": 30,
        "l2_regularization": 5.0,
        "random_state": SEED,
    }


def _run_offline_ablation(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    features: List[str],
    active_cols: List[str],
    climatology: float,
) -> Dict[str, Any]:
    """Native-NaN (26) vs Active-13 vs median-imputed keep_empty_features (26)."""
    native = HistGradientBoostingClassifier(**_hgb_params()).fit(train[features], train["target"])
    active = HistGradientBoostingClassifier(**_hgb_params()).fit(train[active_cols], train["target"])
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    imputed = Pipeline(
        [
            ("imputer", imputer),
            ("model", HistGradientBoostingClassifier(**_hgb_params())),
        ]
    ).fit(train[features], train["target"])
    arms: Dict[str, Any] = {}
    for key, model, cols in (
        ("native_nan_26", native, features),
        ("active_13", active, active_cols),
        ("median_imputed_keep_empty_26", imputed, features),
    ):
        arms[key] = {
            "n_features": len(cols),
            "validation": classification_metrics(
                _positive_proba(model, validation[cols]), validation["target"], climatology
            ),
            "test": classification_metrics(
                _positive_proba(model, test[cols]), test["target"], climatology
            ),
        }
    arms["active_13"]["features_dropped"] = [c for c in features if c not in active_cols]
    arms["median_imputed_keep_empty_26"]["imputer"] = (
        "SimpleImputer(strategy='median', keep_empty_features=True), fit on train"
    )
    result: Dict[str, Any] = {
        "definition": (
            "Native-NaN (26 features) vs Active-13 (features observed in train) vs "
            "median-imputed with keep_empty_features=True (26 features)."
        ),
        "engine": "sklearn HistGradientBoostingClassifier (offline demo)",
        "arms": arms,
        "test_brier_delta_vs_native": {
            "active_13_minus_native": round(
                arms["active_13"]["test"]["brier"] - arms["native_nan_26"]["test"]["brier"], 6
            ),
            "imputed_minus_native": round(
                arms["median_imputed_keep_empty_26"]["test"]["brier"]
                - arms["native_nan_26"]["test"]["brier"],
                6,
            ),
        },
        "features_active_13": list(active_cols),
        "note": (
            "us10y is all-NaN in train (populated only late in test), so the train-active "
            "feature set has 13 columns; no validation/test data is used to choose features."
        ),
    }
    return result


# ---------------------------------------------------------------------------
# Shared evaluation helpers
# ---------------------------------------------------------------------------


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


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _prepare_common() -> Dict[str, Any]:
    frame = load_dataset(DATASET_PATH)
    train, validation, test = split_frames(frame)
    features = feature_columns(frame)
    climatology = float(train["target"].mean())
    active_cols = active_missingness_features(frame, features)
    train_cols = train_active_features(train, features)
    all_nan_cols = structural_all_nan_features(frame, features)
    miss_val = effective_missingness(validation, active_cols)
    miss_test = effective_missingness(test, active_cols)
    return {
        "frame": frame,
        "train": train,
        "validation": validation,
        "test": test,
        "features": features,
        "climatology": climatology,
        "active_cols": active_cols,
        "train_active_cols": train_cols,
        "all_nan_cols": all_nan_cols,
        "miss_val": miss_val,
        "miss_test": miss_test,
    }


def _assemble_result(
    prep: Dict[str, Any],
    metrics_block: Dict[str, Any],
    policy: GatePolicy,
    tuning_info: Dict[str, Any],
    mask_val: np.ndarray,
    mask_test: np.ndarray,
    share_val: float,
    share_test: float,
    ablation: Dict[str, Any],
    bootstrap: Dict[str, Any],
    live: bool,
    selected_effort: Optional[str] = None,
    runner_status: Optional[Dict[str, Any]] = None,
    effort_sweep: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    frame = prep["frame"]
    train, validation, test = prep["train"], prep["validation"], prep["test"]
    features = prep["features"]
    climatology = prep["climatology"]
    miss_val, miss_test = prep["miss_val"], prep["miss_test"]
    gate_block = _build_gate_block(
        metrics_block, policy, tuning_info, validation, test, mask_val, mask_test, share_val, share_test
    )
    meta: Dict[str, Any] = {
        "execution_mode": "live" if live else "offline_demo",
        "live_tabpfn_used": bool(live),
        "seed": SEED,
        "bss_definition": "BSS = 1 - Brier_model / Brier_climatology, climatology = train-split positive rate",
        "missingness_definition": (
            "effective_missingness = per-row NaN rate over the %d feature columns that "
            "are not 100%% NaN across the dataset (the 12 structurally all-NaN "
            "option-surface columns are excluded). The Active-13 ablation drops us10y "
            "(all-NaN in train) as well."
            % len(prep["active_cols"])
        ),
        "all_nan_features": prep["all_nan_cols"],
        "active_missingness_features": prep["active_cols"],
        "train_active_features": prep["train_active_cols"],
        "raw_26col_missingness_mean": {
            "train": round(float(raw_missingness(train, features).mean()), 6),
            "validation": round(float(raw_missingness(validation, features).mean()), 6),
            "test": round(float(raw_missingness(test, features).mean()), 6),
        },
        "effective_missingness_mean": {
            "train": round(float(effective_missingness(train, prep["active_cols"]).mean()), 6),
            "validation": round(float(miss_val.mean()), 6),
            "test": round(float(miss_test.mean()), 6),
        },
        "latency_budget_ms": LATENCY_BUDGET_MS,
        "wall_clock_location": "results/timing.json (live mode only; metrics.json is wall-clock-free)",
        "cluster_bootstrap_definition": bootstrap["method"],
        "n_bootstrap_replicates": int(N_BOOTSTRAP),
        "gate_policy_rule": "validation-derived per-horizon Brier selection (test never used for tuning)",
    }
    if live:
        meta.update(
            {
                "live_backend": runner_status or {"backend": "tabpfn_client"},
                "model_path": "v4_default",
                "thinking_efforts_evaluated": list(THINKING_EFFORTS),
                "thinking_effort_selected": selected_effort,
                "thinking_effort_selection_rule": (
                    "lowest pooled validation Brier; tie-break lower validation log loss, "
                    "then micro before mini; test split not used for selection"
                ),
                "thinking_contract": {
                    "thinking_metric": "log_loss",
                    "group_col": "context",
                    "group_time_col": "row_order",
                    "fit_with_cache": False,
                    "sample_weight": False,
                    "time_col": False,
                },
                "thinking_efforts_skipped": dict(SKIPPED_EFFORTS),
                "offline_demo_path": (
                    "python3 door-08-tabpfn4-thinking/src/benchmark_thinking.py --offline-demo "
                    "(writes results/metrics_offline_demo.json when live metrics.json exists)"
                ),
            }
        )
        models = _live_models(selected_effort)
        title = "TabPFN-4 Thinking OFF vs ON vs Adaptive KC Hybrid Gate (live TabPFN-4 API)"
    else:
        meta.update(
            {
                "live_path": (
                    "python3 door-08-tabpfn4-thinking/src/benchmark_thinking.py --live "
                    "(hosted tabpfn-client >= 0.11.2 + model_path='v4_default'; loaded from "
                    "repo-root .env or environment; fails closed when credentials are absent)"
                ),
                "surrogate_notice": (
                    "OFFLINE DEMO ONLY: Thinking OFF is a median-impute logistic regression "
                    "surrogate and Thinking ON is a soft-voting HistGradientBoosting + "
                    "ExtraTrees + RandomForest surrogate, trained on the official train split "
                    "and evaluated on the official chronological validation/test splits. "
                    "These numbers are not live TabPFN-4 API results."
                ),
            }
        )
        models = OFFLINE_MODELS
        title = "TabPFN-4 Thinking OFF vs ON vs Adaptive KC Hybrid Gate (offline demo)"
    result: Dict[str, Any] = {
        "door": "door-08-tabpfn4-thinking",
        "title": title,
        "dataset": dataset_summary(frame, train, validation, test, features, climatology),
        "meta": meta,
        "models": models,
        "metrics": metrics_block,
        "gate": gate_block,
        "ablation_nan_handling": ablation,
        "cluster_bootstrap": bootstrap,
    }
    if effort_sweep is not None:
        result["thinking_effort_sweep"] = effort_sweep
    result["limitations"] = _make_limitations(result, live=live)
    return result


# ---------------------------------------------------------------------------
# Offline demo benchmark
# ---------------------------------------------------------------------------


def run_offline_benchmark(out_path: Optional[Path] = None) -> Dict[str, Any]:
    """Run the deterministic offline-demo benchmark (no credentials needed)."""
    prep = _prepare_common()
    frame = prep["frame"]
    train, validation, test = prep["train"], prep["validation"], prep["test"]
    features = prep["features"]
    climatology = prep["climatology"]
    miss_val, miss_test = prep["miss_val"], prep["miss_test"]

    off, on = build_offline_estimators()
    off.fit(train[features], train["target"])
    on.fit(train[features], train["target"])

    p_val_off = _positive_proba(off, validation[features])
    p_test_off = _positive_proba(off, test[features])
    p_val_on = _positive_proba(on, validation[features])
    p_test_on = _positive_proba(on, test[features])

    policy, tuning_info = derive_gate_on_validation(
        validation["horizon_key"], p_val_off, p_val_on, validation["target"]
    )
    p_val_hybrid, mask_val, share_val = route_predictions(
        validation["horizon_key"], p_val_off, p_val_on, miss_val, policy
    )
    p_test_hybrid, mask_test, share_test = route_predictions(
        test["horizon_key"], p_test_off, p_test_on, miss_test, policy
    )

    frames_and_probs = {
        "validation": {
            "thinking_off": (validation, p_val_off),
            "thinking_on": (validation, p_val_on),
            "hybrid": (validation, p_val_hybrid),
        },
        "test": {
            "thinking_off": (test, p_test_off),
            "thinking_on": (test, p_test_on),
            "hybrid": (test, p_test_hybrid),
        },
    }
    metrics_block = _evaluate_all_variants(frames_and_probs, climatology)
    ablation = _run_offline_ablation(
        train, validation, test, features, prep["train_active_cols"], climatology
    )
    bootstrap = cluster_bootstrap_metrics(
        test,
        {
            "thinking_off": p_test_off,
            "thinking_on": p_test_on,
            "hybrid": p_test_hybrid,
        },
        climatology,
        n_boot=N_BOOTSTRAP,
        seed=SEED,
    )
    result = _assemble_result(
        prep,
        metrics_block,
        policy,
        tuning_info,
        mask_val,
        mask_test,
        share_val,
        share_test,
        ablation,
        bootstrap,
        live=False,
    )
    if out_path is not None:
        _write_json(Path(out_path), result)
    return result


# ---------------------------------------------------------------------------
# Live TabPFN-4 benchmark
# ---------------------------------------------------------------------------


def _stage_cache_load(cache_path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if cache_path is None:
        return None
    path = Path(cache_path)
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _stage_cache_save(cache_path: Optional[Path], cache: Optional[Dict[str, Any]]) -> None:
    if cache_path is None or cache is None:
        return
    _write_json(Path(cache_path), cache)


def _run_live_stage(
    runner: Any,
    x_train: Any,
    y_train: Any,
    x_val: Any,
    x_test: Any,
    thinking: bool,
    effort: Optional[str],
    cache: Optional[Dict[str, Any]],
    cache_path: Optional[Path],
    cache_key: str,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    if cache is not None and cache_key in cache and cache[cache_key].get("complete"):
        stage = cache[cache_key]
        timing = dict(stage["timing"])
        return (
            np.asarray(stage["val_probs"], dtype=float),
            np.asarray(stage["test_probs"], dtype=float),
            timing,
        )
    print(
        "[door08] live stage: %s (thinking=%s%s)"
        % (cache_key, bool(thinking), ", effort=%s" % effort if thinking else ""),
        flush=True,
    )
    bundle = runner.fit(x_train, y_train, thinking=thinking, thinking_effort=effort)
    val_probs, val_seconds = runner.predict_proba(bundle, x_val)
    test_probs, test_seconds = runner.predict_proba(bundle, x_test)
    timing = {
        "fit_seconds": round(float(bundle.get("fit_seconds", 0.0)), 6),
        "server_fit_timings": bundle.get("server_fit_timings"),
        "predict_seconds": {
            "validation": round(float(val_seconds), 6),
            "test": round(float(test_seconds), 6),
        },
        "rows": {"train": int(len(x_train)), "validation": int(len(x_val)), "test": int(len(x_test))},
    }
    timing["total_seconds"] = round(
        timing["fit_seconds"]
        + timing["predict_seconds"]["validation"]
        + timing["predict_seconds"]["test"],
        6,
    )
    if cache is not None:
        cache[cache_key] = {
            "complete": True,
            "thinking": bool(thinking),
            "thinking_effort": effort if thinking else None,
            "val_probs": [float(v) for v in np.asarray(val_probs, dtype=float)],
            "test_probs": [float(v) for v in np.asarray(test_probs, dtype=float)],
            "timing": timing,
        }
        _stage_cache_save(cache_path, cache)
    return (
        np.asarray(val_probs, dtype=float),
        np.asarray(test_probs, dtype=float),
        timing,
    )


def _api_usage_snapshot() -> Optional[Dict[str, Any]]:
    try:
        from tabpfn_client import get_api_usage  # type: ignore

        text = str(get_api_usage())
    except Exception:
        return None
    match = re.search(r"used\s+(\d+)\s+of\s+.*?(\d+)", text)
    if not match:
        return None
    return {"used_credits": int(match.group(1)), "limit_credits": int(match.group(2))}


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


def run_live_benchmark(
    runner: Optional[Any] = None,
    out_path: Optional[Path] = None,
    timing_path: Optional[Path] = None,
    credential: Optional[str] = None,
    reuse_cache: bool = False,
    cache_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run the genuine TabPFN-4 Thinking benchmark through the live adapter."""
    active_runner = runner if runner is not None else LiveTabPFNRunner(credential=credential)
    prep = _prepare_common()
    frame = prep["frame"]
    train, validation, test = prep["train"], prep["validation"], prep["test"]
    features = prep["features"]
    active_cols = prep["train_active_cols"]
    climatology = prep["climatology"]
    miss_val, miss_test = prep["miss_val"], prep["miss_test"]
    y_train, y_val, y_test = train["target"], validation["target"], test["target"]

    cache_file = Path(cache_path) if cache_path is not None else (Path(out_path).parent / "live_cache.json" if out_path is not None else DEFAULT_CACHE_PATH)
    cache = _stage_cache_load(cache_file) if reuse_cache else {}
    usage_before = _api_usage_snapshot()

    x_train_off = train[features]
    x_val_off = validation[features]
    x_test_off = test[features]
    on_columns = features + list(GROUP_COLUMNS)
    x_train_on = train[on_columns]
    x_val_on = validation[on_columns]
    x_test_on = test[on_columns]

    p_val_off, p_test_off, t_off = _run_live_stage(
        active_runner, x_train_off, y_train, x_val_off, x_test_off,
        thinking=False, effort=None, cache=cache, cache_path=cache_file, cache_key="thinking_off",
    )
    stage_timings: Dict[str, Dict[str, Any]] = {"thinking_off": t_off}
    effort_probs: Dict[str, Tuple[np.ndarray, np.ndarray, Dict[str, Any]]] = {}
    for effort in THINKING_EFFORTS:
        p_val, p_test, timing = _run_live_stage(
            active_runner, x_train_on, y_train, x_val_on, x_test_on,
            thinking=True, effort=effort, cache=cache, cache_path=cache_file,
            cache_key="thinking_on_%s" % effort,
        )
        stage_timings["thinking_on_%s" % effort] = timing
        effort_probs[effort] = (p_val, p_test, timing)

    # Select effort strictly on validation pooled Brier (tie: lower log loss, then micro before mini).
    effort_validation_metrics: Dict[str, Dict[str, float]] = {}
    for effort in THINKING_EFFORTS:
        effort_validation_metrics[effort] = classification_metrics(
            effort_probs[effort][0], y_val, climatology
        )
    selected_effort = min(
        THINKING_EFFORTS,
        key=lambda eff: (
            float(effort_validation_metrics[eff]["brier"]),
            float(effort_validation_metrics[eff]["log_loss"]),
            THINKING_EFFORTS.index(eff),
        ),
    )
    p_val_on, p_test_on, _ = effort_probs[selected_effort]

    policy, tuning_info = derive_gate_on_validation(
        validation["horizon_key"], p_val_off, p_val_on, y_val
    )
    p_val_hybrid, mask_val, share_val = route_predictions(
        validation["horizon_key"], p_val_off, p_val_on, miss_val, policy
    )
    p_test_hybrid, mask_test, share_test = route_predictions(
        test["horizon_key"], p_test_off, p_test_on, miss_test, policy
    )

    frames_and_probs = {
        "validation": {
            "thinking_off": (validation, p_val_off),
            "thinking_on": (validation, p_val_on),
            "hybrid": (validation, p_val_hybrid),
        },
        "test": {
            "thinking_off": (test, p_test_off),
            "thinking_on": (test, p_test_on),
            "hybrid": (test, p_test_hybrid),
        },
    }
    metrics_block = _evaluate_all_variants(frames_and_probs, climatology)

    # Live TabPFN-4 ablation: native NaN (26) = base OFF; Active-13; imputed keep_empty_features.
    p_val_a13, p_test_a13, t_a13 = _run_live_stage(
        active_runner,
        train[active_cols],
        y_train,
        validation[active_cols],
        test[active_cols],
        thinking=False,
        effort=None,
        cache=cache,
        cache_path=cache_file,
        cache_key="ablation_active_13",
    )
    stage_timings["ablation_active_13"] = t_a13
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    imputer.fit(train[features])
    imputed_frames = {
        "train": pd.DataFrame(imputer.transform(train[features]), columns=features),
        "validation": pd.DataFrame(imputer.transform(validation[features]), columns=features),
        "test": pd.DataFrame(imputer.transform(test[features]), columns=features),
    }
    p_val_imp, p_test_imp, t_imp = _run_live_stage(
        active_runner,
        imputed_frames["train"],
        y_train,
        imputed_frames["validation"],
        imputed_frames["test"],
        thinking=False,
        effort=None,
        cache=cache,
        cache_path=cache_file,
        cache_key="ablation_median_imputed_keep_empty_26",
    )
    stage_timings["ablation_median_imputed_keep_empty_26"] = t_imp
    ablation_arms: Dict[str, Any] = {
        "native_nan_26": {
            "n_features": len(features),
            "validation": classification_metrics(p_val_off, y_val, climatology),
            "test": classification_metrics(p_test_off, y_test, climatology),
        },
        "active_13": {
            "n_features": len(active_cols),
            "features_dropped": [c for c in features if c not in active_cols],
            "validation": classification_metrics(p_val_a13, y_val, climatology),
            "test": classification_metrics(p_test_a13, y_test, climatology),
        },
        "median_imputed_keep_empty_26": {
            "n_features": len(features),
            "imputer": "SimpleImputer(strategy='median', keep_empty_features=True), fit on train",
            "validation": classification_metrics(p_val_imp, y_val, climatology),
            "test": classification_metrics(p_test_imp, y_test, climatology),
        },
    }
    ablation = {
        "definition": (
            "Live TabPFN-4 v4_default ablation: native NaN (26 features) vs Active-13 "
            "(features observed in train) vs median-imputed keep_empty_features=True (26 features)."
        ),
        "engine": "tabpfn4_v4_default_live (thinking=False for all ablation arms)",
        "arms": ablation_arms,
        "test_brier_delta_vs_native": {
            "active_13_minus_native": round(
                ablation_arms["active_13"]["test"]["brier"]
                - ablation_arms["native_nan_26"]["test"]["brier"],
                6,
            ),
            "imputed_minus_native": round(
                ablation_arms["median_imputed_keep_empty_26"]["test"]["brier"]
                - ablation_arms["native_nan_26"]["test"]["brier"],
                6,
            ),
        },
        "features_active_13": list(active_cols),
        "note": (
            "us10y is all-NaN in train (populated only late in test), so the train-active "
            "feature set has 13 columns; no validation/test data is used to choose features."
        ),
    }

    bootstrap = cluster_bootstrap_metrics(
        test,
        {
            "thinking_off": p_test_off,
            "thinking_on": p_test_on,
            "hybrid": p_test_hybrid,
        },
        climatology,
        n_boot=N_BOOTSTRAP,
        seed=SEED,
    )

    effort_sweep: Dict[str, Any] = {
        "selection_rule": (
            "lowest pooled validation Brier; tie-break lower validation log loss, then "
            "micro before mini; test split not used for selection"
        ),
        "selected": selected_effort,
        "efforts": {},
    }
    for effort in THINKING_EFFORTS:
        p_val, p_test, _timing = effort_probs[effort]
        effort_sweep["efforts"][effort] = {
            "validation": classification_metrics(p_val, y_val, climatology),
            "test": classification_metrics(p_test, y_test, climatology),
            "selected": bool(effort == selected_effort),
        }

    runner_status = active_runner.status() if hasattr(active_runner, "status") else {"backend": type(active_runner).__name__}
    result = _assemble_result(
        prep,
        metrics_block,
        policy,
        tuning_info,
        mask_val,
        mask_test,
        share_val,
        share_test,
        ablation,
        bootstrap,
        live=True,
        selected_effort=selected_effort,
        runner_status=runner_status,
        effort_sweep=effort_sweep,
    )
    usage_after = _api_usage_snapshot()
    timing = _build_timing_block(
        stage_timings, selected_effort, share_test, len(test), usage_before, usage_after
    )
    if out_path is not None:
        _write_json(Path(out_path), result)
    if timing_path is not None:
        _write_json(Path(timing_path), timing)
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Door 08 benchmark: TabPFN-4 Thinking OFF vs ON vs Adaptive KC Hybrid Gate."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--offline-demo",
        action="store_true",
        help="Deterministic offline demo with scikit-learn surrogates (default, <15s, no credentials).",
    )
    mode.add_argument(
        "--live",
        action="store_true",
        help="Run hosted TabPFN-4 via tabpfn-client (reads TABPFN_TOKEN / TABPFN_API_KEY from repo .env or env).",
    )
    parser.add_argument("--out", default=str(DEFAULT_METRICS_PATH), help="Output metrics JSON path.")
    parser.add_argument(
        "--timing-out",
        default=str(DEFAULT_TIMING_PATH),
        help="Output wall-clock timing JSON path (live mode only).",
    )
    parser.add_argument(
        "--reuse-cache",
        action="store_true",
        help="Resume a live run from an existing live_cache.json (only for interrupted live runs).",
    )
    parser.add_argument("--cache-file", default=str(DEFAULT_CACHE_PATH), help="Live prediction cache path.")
    parser.add_argument("--quiet", action="store_true", help="Suppress the summary output.")
    args = parser.parse_args(argv)
    out_path = Path(args.out)

    if args.live:
        cache_file = Path(args.cache_file)
        try:
            result = run_live_benchmark(
                out_path=out_path,
                timing_path=Path(args.timing_out),
                reuse_cache=bool(args.reuse_cache),
                cache_path=cache_file,
            )
        except LiveTabPFNUnavailable as exc:
            print("[door08] LIVE MODE UNAVAILABLE: %s" % exc, file=sys.stderr)
            return 2
        except Exception as exc:
            print("[door08] LIVE RUN FAILED: %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
            return 1
        if bool(args.reuse_cache) and cache_file.is_file():
            try:
                cache_file.unlink()
            except OSError:
                pass
        if not args.quiet:
            pt = result["metrics"]["pooled"]["test"]
            gate = result["gate"]
            print(
                "[door08] mode=live (TabPFN-4 API) effort=%s test Brier OFF=%.4f ON=%.4f HYBRID=%.4f"
                % (
                    result["meta"]["thinking_effort_selected"],
                    pt["thinking_off"]["brier"],
                    pt["thinking_on"]["brier"],
                    pt["hybrid"]["brier"],
                )
            )
            print(
                "[door08] gate enabled_horizons=%s | validation routed share=%.1f%% | test routed share=%.1f%%"
                % (
                    gate["policy"]["enabled_horizons"],
                    100.0 * gate["validation"]["routed_share"],
                    100.0 * gate["test"]["routed_share"],
                )
            )
            print("[door08] metrics written: %s" % out_path)
            print("[door08] timing written: %s" % args.timing_out)
        return 0

    # Offline demo: never clobber committed live metrics.json / timing.json / charts.
    offline_out = out_path
    redirected = False
    if args.out == str(DEFAULT_METRICS_PATH) and DEFAULT_METRICS_PATH.is_file():
        try:
            existing = json.loads(DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
        if existing.get("meta", {}).get("execution_mode") == "live":
            offline_out = RESULTS_DIR / "metrics_offline_demo.json"
            redirected = True
    start = time.perf_counter()
    result = run_offline_benchmark(out_path=offline_out)
    elapsed = time.perf_counter() - start
    if not args.quiet:
        pt = result["metrics"]["pooled"]["test"]
        gate = result["gate"]
        print("[door08] mode=offline_demo (surrogates, not live TabPFN-4 API; %.1fs)" % elapsed)
        print(
            "[door08] pooled test Brier: OFF=%.4f ON=%.4f HYBRID=%.4f | BSS: OFF=%+.3f ON=%+.3f HYBRID=%+.3f"
            % (
                pt["thinking_off"]["brier"],
                pt["thinking_on"]["brier"],
                pt["hybrid"]["brier"],
                pt["thinking_off"]["bss"],
                pt["thinking_on"]["bss"],
                pt["hybrid"]["bss"],
            )
        )
        print(
            "[door08] gate enabled_horizons=%s validation routed share=%.1f%% test routed share=%.1f%%"
            % (
                gate["policy"]["enabled_horizons"],
                100.0 * gate["validation"]["routed_share"],
                100.0 * gate["test"]["routed_share"],
            )
        )
        print("[door08] offline metrics written: %s" % offline_out)
        if redirected:
            print("[door08] note: kept live results/metrics.json untouched; wrote offline demo to %s" % offline_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
