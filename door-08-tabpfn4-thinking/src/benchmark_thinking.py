#!/usr/bin/env python3
"""Door 08 — TabPFN-4 Thinking benchmark (dual-mode).

Modes
-----
``--offline-demo`` (default)
    Deterministic, seeded, dependency-light evaluation on the official splits.
    Uses scikit-learn surrogates (fast logistic model for Thinking OFF, nonlinear
    soft-voting ensemble for Thinking ON). All numbers are labelled offline demo;
    they are NOT live TabPFN-4 API results. Runs in well under 15 seconds.

``--live``
    Uses the real TabPFN-4 client through :class:`src.tabpfn_adapter.LiveTabPFNRunner`
    (``tabpfn_client`` with ``TABPFN_API_KEY`` from the environment, or local
    ``tabpfn``) with the Thinking flag toggled per variant. Fails loudly with a
    non-zero exit code when the package or credential is missing.

Writes ``results/metrics.json`` (deterministic except measured latency values).
Charts are rendered separately by ``src/plot_pareto.py`` from that JSON.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
        DEFAULT_MARGIN_GRID,
        GatePolicy,
        policy_to_dict,
        route_predictions,
        tune_gate_on_validation,
    )
    from .data import (
        DATASET_PATH,
        DATASET_REL,
        DOOR_DIR,
        HORIZONS,
        EPS,
        HORIZON_DISPLAY,
        SEED,
        active_missingness_features,
        classification_metrics,
        dataset_summary,
        effective_missingness,
        feature_columns,
        load_dataset,
        raw_missingness,
        split_frames,
        structural_all_nan_features,
    )
    from .tabpfn_adapter import LiveTabPFNRunner, LiveTabPFNUnavailable
except ImportError:  # direct script mode (python src/benchmark_thinking.py)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from adaptive_thinking_gate import (  # type: ignore
        DEFAULT_MARGIN_GRID,
        GatePolicy,
        policy_to_dict,
        route_predictions,
        tune_gate_on_validation,
    )
    from data import (  # type: ignore
        DATASET_PATH,
        DATASET_REL,
        DOOR_DIR,
        EPS,
        HORIZON_DISPLAY,
        HORIZONS,
        SEED,
        active_missingness_features,
        classification_metrics,
        dataset_summary,
        effective_missingness,
        feature_columns,
        load_dataset,
        raw_missingness,
        split_frames,
        structural_all_nan_features,
    )
    from tabpfn_adapter import LiveTabPFNRunner, LiveTabPFNUnavailable  # type: ignore

warnings.filterwarnings("ignore")

RESULTS_DIR = DOOR_DIR / "results"
DEFAULT_METRICS_PATH = RESULTS_DIR / "metrics.json"
LATENCY_BUDGET_MS = 200.0
LATENCY_SAMPLE_ROWS = 32
LATENCY_REPEATS = 4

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
            "rule": "(horizon == 0dte and |p_off - 0.5| < margin) or effective_missingness > threshold",
            "thresholds_tuned_on": "validation only",
        },
    },
}

LIVE_MODELS: Dict[str, Dict[str, Any]] = {
    "thinking_off": {
        "display_name": "TabPFN-4 Thinking OFF (live)",
        "engine": "live_tabpfn4(thinking=False)",
    },
    "thinking_on": {
        "display_name": "TabPFN-4 Thinking ON (live)",
        "engine": "live_tabpfn4(thinking=True)",
    },
    "hybrid": {
        "display_name": "Adaptive KC Hybrid Gate (live)",
        "engine": "gate(live thinking_off -> live thinking_on)",
    },
}


# ---------------------------------------------------------------------------
# Offline surrogate estimators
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
                HistGradientBoostingClassifier(
                    max_iter=100,
                    max_leaf_nodes=15,
                    learning_rate=0.05,
                    min_samples_leaf=30,
                    l2_regularization=5.0,
                    random_state=SEED,
                ),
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


def _run_nan_ablation(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    features: List[str],
    climatology: float,
) -> Dict[str, Any]:
    """Native-NaN HistGradientBoosting vs median-imputation HistGradientBoosting."""
    native = HistGradientBoostingClassifier(**_hgb_params()).fit(train[features], train["target"])
    imputed = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingClassifier(**_hgb_params())),
        ]
    ).fit(train[features], train["target"])
    result: Dict[str, Any] = {}
    for label, model in (("hgb_native_nan", native), ("hgb_median_imputed", imputed)):
        result[label] = {
            "validation": classification_metrics(
                _positive_proba(model, validation[features]), validation["target"], climatology
            ),
            "test": classification_metrics(
                _positive_proba(model, test[features]), test["target"], climatology
            ),
        }
    native_brier = result["hgb_native_nan"]["test"]["brier"]
    imputed_brier = result["hgb_median_imputed"]["test"]["brier"]
    result["test_brier_delta_imputed_minus_native"] = round(imputed_brier - native_brier, 6)
    result["note"] = (
        "Positive delta means the native-NaN HGB branch has the lower test Brier; "
        "the 12 structurally all-NaN columns carry no row-level signal."
    )
    return result


# ---------------------------------------------------------------------------
# Latency benchmark
# ---------------------------------------------------------------------------


def _summarize_latency(values_ms: np.ndarray, routed_share: Optional[float] = None) -> Dict[str, Any]:
    flat = np.asarray(values_ms, dtype=float).reshape(-1)
    p50 = float(np.percentile(flat, 50))
    p99 = float(np.percentile(flat, 99))
    mean = float(np.mean(flat))
    out: Dict[str, Any] = {
        "mean_ms": round(mean, 3),
        "p50_ms": round(p50, 3),
        "p99_ms": round(p99, 3),
        "samples": int(flat.size),
        "within_200ms_budget": bool(p99 <= LATENCY_BUDGET_MS),
    }
    if routed_share is not None:
        out["routed_on_share"] = round(float(routed_share), 6)
    return out


def measure_latency(
    off_estimator: Any,
    on_estimator: Any,
    test: pd.DataFrame,
    features: List[str],
    routed_mask_test: np.ndarray,
    sample_rows: int = LATENCY_SAMPLE_ROWS,
    repeats: int = LATENCY_REPEATS,
) -> Dict[str, Any]:
    """Measure single-row predict_proba latency (ms) on deterministic sample rows.

    The hybrid path runs the OFF model on every tick and additionally the ON model
    on routed ticks, so its per-row timing is ``off_time + routed * on_time``.
    """
    n = len(test)
    n_sample = int(min(sample_rows, n))
    idx = np.unique(np.linspace(0, n - 1, num=n_sample).astype(int))
    x_sample = test[features].iloc[idx]
    # Warm-up (not recorded).
    for _ in range(3):
        off_estimator.predict_proba(x_sample.iloc[:2])
        on_estimator.predict_proba(x_sample.iloc[:2])
    off_times = np.zeros((repeats, len(idx)), dtype=float)
    on_times = np.zeros((repeats, len(idx)), dtype=float)
    for repeat in range(repeats):
        for j in range(len(idx)):
            row = x_sample.iloc[[j]]
            start = time.perf_counter()
            off_estimator.predict_proba(row)
            off_times[repeat, j] = (time.perf_counter() - start) * 1000.0
            start = time.perf_counter()
            on_estimator.predict_proba(row)
            on_times[repeat, j] = (time.perf_counter() - start) * 1000.0
    mask_sample = np.asarray(routed_mask_test, dtype=bool)[idx]
    hybrid_times = off_times + on_times * mask_sample[None, :]
    off_summary = _summarize_latency(off_times)
    on_summary = _summarize_latency(on_times)
    hybrid_summary = _summarize_latency(
        hybrid_times, routed_share=float(np.mean(np.asarray(routed_mask_test, dtype=bool)))
    )
    off_cost = float(off_summary["mean_ms"])
    on_cost = float(on_summary["mean_ms"])
    hybrid_cost = float(hybrid_summary["mean_ms"])
    ratio = (on_cost / off_cost) if off_cost > 0 else float("nan")
    off_summary["relative_compute_cost"] = 1.0
    on_summary["relative_compute_cost"] = round(float(ratio), 3)
    hybrid_summary["relative_compute_cost"] = round(
        hybrid_cost / off_cost if off_cost > 0 else float("nan"), 3
    )
    if on_cost > off_cost > 0:
        extra_fraction = (hybrid_cost - off_cost) / (on_cost - off_cost)
    else:
        extra_fraction = None
    hybrid_summary["extra_latency_fraction_vs_always_on_mean"] = (
        round(float(extra_fraction), 4) if extra_fraction is not None else None
    )
    return {
        "protocol": {
            "method": "single-row predict_proba (pandas DataFrame row) with time.perf_counter",
            "warmup_calls_per_model": 3,
            "sample_rows": int(len(idx)),
            "repeats": int(repeats),
            "measurements_per_model": int(off_times.size),
            "sample_selection": "np.linspace over official test rows (deterministic)",
            "hybrid_model": "off_time + routed_mask * on_time (OFF always runs, ON on routed ticks)",
            "budget_ms": LATENCY_BUDGET_MS,
            "compute_cost_definition": "relative_compute_cost = mean latency per row / Thinking OFF mean latency per row; hybrid mean measured with OFF always and ON on routed ticks",
            "extra_latency_fraction_definition": "(hybrid mean - OFF mean) / (ON mean - OFF mean); 1.0 would equal always-ON extra latency",
            "note": "Latency is hardware-dependent and is the only non-deterministic field in metrics.json.",
        },
        "thinking_off": off_summary,
        "thinking_on": on_summary,
        "hybrid": hybrid_summary,
    }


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


def _latency_limitations(result: Dict[str, Any]) -> List[str]:
    test_brier = result["metrics"]["pooled"]["test"]
    gate = result["gate"]
    capture = gate["gain_capture"]["test"]
    off_bss = test_brier["thinking_off"]["bss"]
    on_bss = test_brier["thinking_on"]["bss"]
    hyb_bss = test_brier["hybrid"]["bss"]
    delta = gate["delta_brier_by_horizon"]["test"]
    notes = [
        "Offline-demo numbers come from scikit-learn surrogates, not from the live TabPFN-4 service; live mode is implemented separately (--live) and was not used for these numbers.",
        "Test-period label drift is large: test positive rate %.3f vs train %.3f, so all models show low or negative Brier Skill Score against the train climatology (OFF %.3f, ON %.3f, Hybrid %.3f on test)."
        % (
            result["dataset"]["splits"]["test"]["positive_rate"],
            result["dataset"]["splits"]["train"]["positive_rate"],
            off_bss,
            on_bss,
            hyb_bss,
        ),
        "Effective missingness is measured over the %d columns that are not 100%%-NaN across the dataset (the %d structurally all-NaN option-surface columns are excluded; raw 26-column missingness is ~50%% for every row and is not row-informative). With the %.2f threshold, the missingness rule fires on %d validation and %d test rows."
        % (
            len(result["meta"]["active_missingness_features"]),
            len(result["meta"]["all_nan_features"]),
            result["gate"]["policy"]["missingness_threshold"],
            result["meta"]["effective_missingness_rows_over_threshold"]["validation"],
            result["meta"]["effective_missingness_rows_over_threshold"]["test"],
        ),
        "Hybrid Brier gain capture on test is %.1f%% of the pooled Thinking ON gain (gate routed %.1f%% of ticks); the test gain of the ON surrogate is concentrated outside the 0dte uncertainty gate (swing Δ Brier %+.4f, short_swing %+.4f, 0dte %+.4f)."
        % (
            (100.0 * capture["capture_ratio"]) if capture["capture_ratio"] is not None else float("nan"),
            100.0 * gate["test"]["routed_share"],
            delta["swing"]["thinking_on"],
            delta["short_swing"]["thinking_on"],
            delta["0dte"]["thinking_on"],
        ),
        "Measured per-row latencies are far below the 200 ms live-trading budget on this machine; the relative compute cost (ON vs OFF) is the meaningful trade-off, and hybrid p99 can approach ON p99 when routed ticks fall in the tail.",
        "The gate thresholds (uncertainty margin) were tuned on the validation split inside a pre-registered routed-share band [%.2f, %.2f]; the test split was only used for reporting."
        % (
            gate["policy"]["share_band"][0],
            gate["policy"]["share_band"][1],
        ),
    ]
    return notes


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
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
        "all_nan_cols": all_nan_cols,
        "miss_val": miss_val,
        "miss_test": miss_test,
    }


# ---------------------------------------------------------------------------
# Offline demo benchmark
# ---------------------------------------------------------------------------


def run_offline_benchmark(
    out_path: Optional[Path] = None,
    with_latency: bool = True,
) -> Dict[str, Any]:
    """Run the deterministic offline-demo benchmark and write metrics.json."""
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

    # Tune gate thresholds on validation only.
    policy, tuning_info = tune_gate_on_validation(
        validation["horizon_key"],
        p_val_off,
        p_val_on,
        validation["target"],
        miss_val,
        margin_grid=DEFAULT_MARGIN_GRID,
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

    latency_block: Optional[Dict[str, Any]] = None
    if with_latency:
        latency_block = measure_latency(off, on, test, features, mask_test)

    pooled_val = metrics_block["pooled"]["validation"]
    pooled_test = metrics_block["pooled"]["test"]
    gate_block: Dict[str, Any] = {
        "policy": policy_to_dict(policy),
        "tuning": tuning_info,
        "validation": {
            "routed_on_rows": int(mask_val.sum()),
            "routed_share": round(float(share_val), 6),
            "brier_off": pooled_val["thinking_off"]["brier"],
            "brier_on": pooled_val["thinking_on"]["brier"],
            "brier_hybrid": pooled_val["hybrid"]["brier"],
        },
        "test": {
            "routed_on_rows": int(mask_test.sum()),
            "routed_share": round(float(share_test), 6),
            "brier_off": pooled_test["thinking_off"]["brier"],
            "brier_on": pooled_test["thinking_on"]["brier"],
            "brier_hybrid": pooled_test["hybrid"]["brier"],
            "routed_share_by_horizon": {
                key: round(float(mask_test[test["horizon_key"].to_numpy() == key].mean()), 6)
                for key in HORIZONS
            },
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

    ablation_block = _run_nan_ablation(train, validation, test, features, climatology)

    result: Dict[str, Any] = {
        "door": "door-08-tabpfn4-thinking",
        "title": "TabPFN-4 Thinking OFF vs ON vs Adaptive KC Hybrid Gate",
        "dataset": dataset_summary(frame, train, validation, test, features, climatology),
        "meta": {
            "execution_mode": "offline_demo",
            "live_tabpfn_used": False,
            "live_path": "python3 door-08-tabpfn4-thinking/src/benchmark_thinking.py --live (requires tabpfn/tabpfn-client + TABPFN_API_KEY; not used for these numbers)",
            "seed": SEED,
            "surrogate_notice": (
                "OFFLINE DEMO ONLY: Thinking OFF is a median-impute logistic regression "
                "surrogate and Thinking ON is a soft-voting HistGradientBoosting + "
                "ExtraTrees + RandomForest surrogate, trained on the official train split "
                "and evaluated on the official chronological validation/test splits. "
                "These numbers are not live TabPFN-4 API results."
            ),
            "bss_definition": "BSS = 1 - Brier_model / Brier_climatology, climatology = train-split positive rate",
            "missingness_definition": (
                "effective_missingness = per-row NaN rate over the %d feature columns that "
                "are not 100%% NaN on the train split (the %d structurally all-NaN "
                "option-surface columns are excluded; raw 26-column missingness averages "
                "~50%% on every row and is not row-informative)."
                % (len(prep["active_cols"]), len(prep["all_nan_cols"]))
            ),
            "all_nan_features": prep["all_nan_cols"],
            "active_missingness_features": prep["active_cols"],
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
            "effective_missingness_rows_over_threshold": {
                "validation": int((miss_val > policy.missingness_threshold).sum()),
                "test": int((miss_test > policy.missingness_threshold).sum()),
            },
            "missingness_threshold": policy.missingness_threshold,
            "latency_budget_ms": LATENCY_BUDGET_MS,
        },
        "models": OFFLINE_MODELS,
        "metrics": metrics_block,
        "gate": gate_block,
        "ablation_nan_handling": ablation_block,
        "latency": latency_block,
    }
    result["limitations"] = _latency_limitations(result)
    if out_path is not None:
        _write_json(Path(out_path), result)
    return result


# ---------------------------------------------------------------------------
# Live TabPFN-4 benchmark (requires package + TABPFN_API_KEY)
# ---------------------------------------------------------------------------


def run_live_benchmark(
    runner: Optional[Any] = None,
    out_path: Optional[Path] = None,
    credential: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the real TabPFN-4 Thinking OFF/ON benchmark through the live adapter."""
    active_runner = runner if runner is not None else LiveTabPFNRunner(credential=credential)
    prep = _prepare_common()
    frame = prep["frame"]
    train, validation, test = prep["train"], prep["validation"], prep["test"]
    features = prep["features"]
    climatology = prep["climatology"]
    miss_val, miss_test = prep["miss_val"], prep["miss_test"]
    x_train, y_train = train[features], train["target"]

    p_val_off = np.asarray(active_runner.fit_predict(x_train, y_train, validation[features], thinking=False), dtype=float)
    p_test_off = np.asarray(active_runner.fit_predict(x_train, y_train, test[features], thinking=False), dtype=float)
    p_val_on = np.asarray(active_runner.fit_predict(x_train, y_train, validation[features], thinking=True), dtype=float)
    p_test_on = np.asarray(active_runner.fit_predict(x_train, y_train, test[features], thinking=True), dtype=float)

    policy, tuning_info = tune_gate_on_validation(
        validation["horizon_key"], p_val_off, p_val_on, validation["target"], miss_val,
        margin_grid=DEFAULT_MARGIN_GRID,
    )
    p_val_hybrid, mask_val, share_val = route_predictions(
        validation["horizon_key"], p_val_off, p_val_on, miss_val, policy
    )
    p_test_hybrid, mask_test, share_test = route_predictions(
        test["horizon_key"], p_test_off, p_test_on, miss_test, policy
    )
    metrics_block = _evaluate_all_variants(
        {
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
        },
        climatology,
    )
    pv, pt = metrics_block["pooled"]["validation"], metrics_block["pooled"]["test"]
    result: Dict[str, Any] = {
        "door": "door-08-tabpfn4-thinking",
        "title": "TabPFN-4 Thinking OFF vs ON vs Adaptive KC Hybrid Gate (live)",
        "dataset": dataset_summary(frame, train, validation, test, features, climatology),
        "meta": {
            "execution_mode": "live",
            "live_tabpfn_used": True,
            "live_runner": active_runner.status() if hasattr(active_runner, "status") else {"backend": type(active_runner).__name__},
            "seed": SEED,
            "bss_definition": "BSS = 1 - Brier_model / Brier_climatology, climatology = train-split positive rate",
            "missingness_definition": "effective_missingness over train-active feature columns (see offline docs)",
            "all_nan_features": prep["all_nan_cols"],
            "active_missingness_features": prep["active_cols"],
            "missingness_threshold": policy.missingness_threshold,
            "latency_budget_ms": LATENCY_BUDGET_MS,
        },
        "models": LIVE_MODELS,
        "metrics": metrics_block,
        "gate": {
            "policy": policy_to_dict(policy),
            "tuning": tuning_info,
            "validation": {
                "routed_on_rows": int(mask_val.sum()),
                "routed_share": round(float(share_val), 6),
                "brier_off": pv["thinking_off"]["brier"],
                "brier_on": pv["thinking_on"]["brier"],
                "brier_hybrid": pv["hybrid"]["brier"],
            },
            "test": {
                "routed_on_rows": int(mask_test.sum()),
                "routed_share": round(float(share_test), 6),
                "brier_off": pt["thinking_off"]["brier"],
                "brier_on": pt["thinking_on"]["brier"],
                "brier_hybrid": pt["hybrid"]["brier"],
            },
            "gain_capture": {
                "validation": _gain_capture(pv["thinking_off"]["brier"], pv["thinking_on"]["brier"], pv["hybrid"]["brier"], share_val),
                "test": _gain_capture(pt["thinking_off"]["brier"], pt["thinking_on"]["brier"], pt["hybrid"]["brier"], share_test),
            },
        },
        "latency": None,
        "ablation_nan_handling": None,
    }
    if out_path is not None:
        _write_json(Path(out_path), result)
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
        help="Run the real TabPFN-4 client (requires tabpfn/tabpfn-client and TABPFN_API_KEY in env).",
    )
    parser.add_argument("--out", default=str(DEFAULT_METRICS_PATH), help="Output metrics JSON path.")
    parser.add_argument("--quiet", action="store_true", help="Suppress the summary output.")
    args = parser.parse_args(argv)
    out_path = Path(args.out)

    if args.live:
        try:
            result = run_live_benchmark(out_path=out_path)
        except LiveTabPFNUnavailable as exc:
            print("[door08] LIVE MODE UNAVAILABLE: %s" % exc, file=sys.stderr)
            return 2
        if not args.quiet:
            pt = result["metrics"]["pooled"]["test"]
            print("[door08] mode=live test Brier OFF=%.4f ON=%.4f HYBRID=%.4f" % (
                pt["thinking_off"]["brier"], pt["thinking_on"]["brier"], pt["hybrid"]["brier"]))
            print("[door08] metrics written: %s" % out_path)
        return 0

    start = time.perf_counter()
    result = run_offline_benchmark(out_path=out_path, with_latency=True)
    elapsed = time.perf_counter() - start
    if not args.quiet:
        pt = result["metrics"]["pooled"]["test"]
        gate = result["gate"]
        lat = result["latency"]
        print("[door08] mode=offline_demo (surrogates, not live TabPFN-4 API)")
        print("[door08] pooled test Brier: OFF=%.4f ON=%.4f HYBRID=%.4f | BSS: OFF=%+.3f ON=%+.3f HYBRID=%+.3f" % (
            pt["thinking_off"]["brier"], pt["thinking_on"]["brier"], pt["hybrid"]["brier"],
            pt["thinking_off"]["bss"], pt["thinking_on"]["bss"], pt["hybrid"]["bss"]))
        print("[door08] gate margin=%.2f validation routed share=%.1f%% test routed share=%.1f%%" % (
            gate["policy"]["uncertainty_margin"], 100.0 * gate["validation"]["routed_share"],
            100.0 * gate["test"]["routed_share"]))
        print("[door08] latency p50/p99 ms: OFF %.2f/%.2f | ON %.2f/%.2f | HYBRID %.2f/%.2f" % (
            lat["thinking_off"]["p50_ms"], lat["thinking_off"]["p99_ms"],
            lat["thinking_on"]["p50_ms"], lat["thinking_on"]["p99_ms"],
            lat["hybrid"]["p50_ms"], lat["hybrid"]["p99_ms"]))
        print("[door08] metrics written: %s (%.1fs)" % (out_path, elapsed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
