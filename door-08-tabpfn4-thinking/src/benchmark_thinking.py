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
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

try:  # package mode (python -m src.benchmark_thinking)
    from . import cache_io, metrics_stats, models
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
    import cache_io  # type: ignore
    import metrics_stats  # type: ignore
    import models  # type: ignore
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

# Backward-compatible re-exports of the split-out layers.
for _module in (cache_io, metrics_stats, models):
    for _name in _module.__all__:
        globals()[_name] = getattr(_module, _name)
del _module, _name

warnings.filterwarnings("ignore")

RESULTS_DIR = DOOR_DIR / "results"


DEFAULT_METRICS_PATH = RESULTS_DIR / "metrics.json"


DEFAULT_TIMING_PATH = RESULTS_DIR / "timing.json"


DEFAULT_CACHE_PATH = RESULTS_DIR / "live_cache.json"


N_BOOTSTRAP = 1000


THINKING_EFFORTS = ("micro", "mini")


GROUP_COLUMNS = ("context", "row_order")


SKIPPED_EFFORTS = {
    "medium": (
        "Skipped: estimate_cost quoted 2,966,400 quota units for thinking_fit "
        "(3042x26), above the 1,600,000 door quota cap; micro and mini were run live."
    )
}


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
