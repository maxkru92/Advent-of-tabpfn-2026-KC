#!/usr/bin/env python3
"""Door 10 benchmark: Predictive Quant Agent on door08 0DTE contexts.

Usage (from repo root or from the door folder):
    python3 src/benchmark_agent.py --offline-demo
    python3 src/benchmark_agent.py --live

Offline-demo is deterministic, seeded and needs no TabPFN package or API key.
It runs a scikit-learn HistGradientBoosting surrogate (Platt-calibrated on the
official validation split) and labels every result ``tabpfn4_offline_surrogate``.
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent
if str(DOOR_DIR) not in sys.path:
    sys.path.insert(0, str(DOOR_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent import DEMO_QUERIES, evaluation_suite_report, router_suite_report, run_lookup  # noqa: E402
from src.metrics_utils import binary_metrics  # noqa: E402
from src.tabpfn_tool import (  # noqa: E402
    DOOR08_FEATURES,
    DOOR08_PATH,
    DOOR15_PATH,
    SEED,
    LiveBackendUnavailable,
    build_context_windows,
    build_tabpfn_tool,
    dataset_meta,
    load_dataset,
    preflight_check,
)

HGB_PARAMS: Dict[str, Any] = {
    "max_iter": 100,
    "max_depth": 2,
    "learning_rate": 0.05,
    "min_samples_leaf": 25,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": SEED,
}
ACTION_THRESHOLD = 0.58
N_WINDOWS = 5


def _climatology_metrics(y_true: np.ndarray, p_const: float, brier_ref: float) -> Dict[str, Any]:
    metrics = binary_metrics(y_true, np.full(len(y_true), p_const), brier_reference=brier_ref)
    return metrics


def choose_metrics_path(results_dir: Path, mode: str) -> Path:
    """Keep committed live metrics intact when an offline check is run later."""
    target = results_dir / "metrics.json"
    if mode == "offline-demo" and target.is_file():
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
            if bool(existing.get("meta", {}).get("live_tabpfn_used")):
                return results_dir / "metrics_offline_demo.json"
        except Exception:
            pass
    return target


def _api_usage_credits() -> Optional[int]:
    """Parse current hosted-API used credits without exposing any credential."""
    try:
        from tabpfn_client import get_api_usage, set_access_token
        from src.tabpfn_tool import _load_live_credential

        credential_value = _load_live_credential()
        if credential_value:
            set_access_token(credential_value)
        text = str(get_api_usage())
        match = re.search(r"used\s+(\d+)\s+of", text)
        return int(match.group(1)) if match else None
    except Exception:
        return None


def run_benchmark(mode: str = "offline-demo", quiet: bool = False) -> Dict[str, Any]:
    started = time.perf_counter()
    credits_before = _api_usage_credits() if mode == "live" else None

    tool = build_tabpfn_tool(mode=mode, horizon="0dte")
    dataset_id = "door08_tabpfn4_thinking"
    meta = dataset_meta(dataset_id)
    df = load_dataset(dataset_id)
    subset = df[df["horizon"] == "0dte"].reset_index(drop=True)
    train = subset[subset["split"] == "train"].reset_index(drop=True)
    validation = subset[subset["split"] == "validation"].reset_index(drop=True)
    test = subset[subset["split"] == "test"].reset_index(drop=True)
    y_train = train["target"].astype(int).to_numpy()
    y_test = test["target"].astype(int).to_numpy()

    # Fail-closed preflight on the scoring frame before any prediction is reported.
    pre = preflight_check(
        test,
        feature_columns=DOOR08_FEATURES,
        target_column="target",
        task_type="classification",
        max_rows=500,
        max_features=64,
        require_chronology=True,
    )
    if not pre.ok:
        raise RuntimeError("Preflight failed on door08 0dte test frame: %s" % "; ".join(pre.errors))

    primary_probs = np.asarray(tool.predict_proba(test), dtype=float)
    if mode == "offline-demo":
        raw_hgb_probs = np.asarray(tool.predict_proba_array(test, base=True), dtype=float)
    else:
        raw_hgb = HistGradientBoostingClassifier(**HGB_PARAMS).fit(train[DOOR08_FEATURES], y_train)
        raw_hgb_probs = np.asarray(raw_hgb.predict_proba(test[DOOR08_FEATURES]), dtype=float)[:, 1]

    lr = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(max_iter=3000, C=0.3, random_state=SEED),
    )
    lr.fit(train[DOOR08_FEATURES], y_train)
    lr_probs = np.asarray(lr.predict_proba(test[DOOR08_FEATURES]), dtype=float)[:, 1]

    train_prev = float(y_train.mean())
    climatology_probs = np.full(len(y_test), train_prev, dtype=float)
    brier_ref = float(brier_score_loss(y_test, climatology_probs))

    primary_key = "tabpfn4_offline_surrogate" if mode == "offline-demo" else "tabpfn4_live"
    models: Dict[str, Any] = {
        primary_key: {
            "display_name": tool.display_name,
            "engine": tool.engine,
            "calibration": tool.calibration_,
            **binary_metrics(y_test, primary_probs, brier_reference=brier_ref),
        },
        "logistic_regression": {
            "display_name": "Logistic Regression baseline",
            "engine": "sklearn.linear_model.LogisticRegression",
            **binary_metrics(y_test, lr_probs, brier_reference=brier_ref),
        },
        "hist_gradient_boosting_uncalibrated": {
            "display_name": "HistGradientBoosting baseline (uncalibrated)",
            "engine": "sklearn.ensemble.HistGradientBoostingClassifier",
            **binary_metrics(y_test, raw_hgb_probs, brier_reference=brier_ref),
        },
        "climatology_train_prevalence": {
            "display_name": "Climatology (train prevalence)",
            "engine": "constant_train_prevalence",
            **_climatology_metrics(y_test, train_prev, brier_ref),
        },
    }

    per_symbol: Dict[str, Any] = {}
    for symbol in sorted(test["symbol"].unique().tolist()):
        mask = (test["symbol"] == symbol).to_numpy()
        per_symbol[symbol] = binary_metrics(y_test[mask], primary_probs[mask], brier_reference=brier_ref)

    try:
        lofo_global = tool.global_lofo(test, max_rows=120, top_k=10, base_probs=primary_probs)
    except Exception:
        lofo_global = []

    windows = build_context_windows(test, primary_probs, horizon="0dte", n_windows=N_WINDOWS, threshold=ACTION_THRESHOLD)
    top_windows = windows[:8]
    above_threshold = int(sum(1 for w in windows if w["above_threshold"]))

    router_report = router_suite_report()
    eval_suite = evaluation_suite_report()
    lookup_result = run_lookup({"dataset": "door15_rel_vol_regime", "metric": "vix", "aggregation": "max", "split": "test"})
    door15 = pd.read_parquet(DOOR15_PATH)
    pandas_max = float(door15.loc[door15["split"] == "test", "vix"].max())
    lookup_check = {
        "query": DEMO_QUERIES[0],
        "agent_value": lookup_result.get("value"),
        "pandas_value": round(pandas_max, 4),
        "match": bool(lookup_result.get("ok") and abs(float(lookup_result["value"]) - pandas_max) < 1e-4),
        "rows_in_test_split": int((door15["split"] == "test").sum()),
    }

    runtime_seconds = round(time.perf_counter() - started, 2)
    credits_after = _api_usage_credits() if mode == "live" else None
    credits_spent = (
        int(credits_after - credits_before)
        if credits_before is not None and credits_after is not None
        else None
    )
    execution_mode = "offline_demo" if mode == "offline-demo" else "live"
    notes = (
        [
            "Live results from tabpfn-client>=0.11.2 TabPFN-4 (model_path='v4_default') fitted on the official train split and Platt-calibrated on the official validation split; test is untouched.",
            "The live path loads credentials from the repo-root .env via python-dotenv and fails closed if tabpfn-client or the credential is unavailable.",
            "Target is the MDQO pfn_context binary label y (referred to as breakout probability in the agent UI); the tool is scoped to the official 0dte horizon.",
            "All 26 canonical features are passed through; 12 all-NaN option-surface columns stay NaN and use TabPFN-4 native missingness handling.",
            "The 25-query evaluation suite is self-authored; it is a sanity check, not an independent benchmark.",
        ]
        if mode == "live"
        else [
            "Offline-demo results use a deterministic HistGradientBoosting surrogate (Platt-calibrated on the official validation split) on the official chronological splits; they are not live TabPFN-4 API results.",
            "Run with --live (tabpfn-client>=0.11.2 + repo-root .env credential) to replace the surrogate; --live fails closed if no backend or credential is available.",
            "Target is the MDQO pfn_context binary label y (referred to as breakout probability in the agent UI); the tool is scoped to the official 0dte horizon.",
            "All 26 canonical features are passed through; 12 all-NaN option-surface columns stay NaN.",
            "The 25-query evaluation suite is self-authored; it is a sanity check, not an independent benchmark.",
        ]
    )
    metrics: Dict[str, Any] = {
        "meta": {
            "door": "door-10-best-predictive-agent",
            "execution_mode": execution_mode,
            "live_tabpfn_used": bool(mode == "live"),
            "engine": tool.engine,
            "display_name": tool.display_name,
            "calibration": tool.calibration_,
            "seed": SEED,
            "task_type": "binary_classification",
            "primary_task": "Door 08 0DTE breakout probability (calibrated P(target=1))",
            "action_threshold": ACTION_THRESHOLD,
            "sklearn_version": sklearn.__version__,
            "python_version": platform.python_version(),
            "runtime_seconds": runtime_seconds,
            "notes": notes,
        },
        "live_model": {
            "model_path": "v4_default" if mode == "live" else None,
            "client": "tabpfn-client" if mode == "live" else None,
        },
        "dataset": {
            "id": dataset_id,
            "path": "shared/datasets/door08_tabpfn4_thinking.parquet",
            "rows_total": int(len(df)),
            "feature_count": len(DOOR08_FEATURES),
            "all_nan_feature_count": int(sum(1 for f in DOOR08_FEATURES if df[f].isna().all())),
            "horizon": "0dte",
            "rows_in_horizon": int(len(subset)),
            "split_counts": {
                "train": int(len(train)),
                "validation": int(len(validation)),
                "test": int(len(test)),
            },
            "positive_rate": {
                "train": round(float(y_train.mean()), 4),
                "validation": round(float(validation["target"].mean()), 4),
                "test": round(float(y_test.mean()), 4),
            },
            "target_definition": meta["target"]["definition"],
            "source_provenance": "shared/datasets/MANIFEST.json",
            "provenance_source": "shared/datasets/door08_tabpfn4_thinking.parquet",
        },
        "preflight_test_slice": pre.to_dict(),
        "models": models,
        "primary_model": primary_key,
        "per_symbol": per_symbol,
        "lofo_global_drivers": lofo_global,
        "context_windows": top_windows,
        "context_windows_total": int(len(windows)),
        "context_windows_above_threshold": above_threshold,
        "context_window_method": "Per symbol (ES/SPX/SPY), 75 chronological 0dte test rows split into 5 equal windows (n=15 each); 90% CI is the normal approximation for the mean calibrated probability.",
        "router": router_report,
        "evaluation_suite": eval_suite,
        "lookup_check": lookup_check,
        "cost": {
            "runtime_seconds": runtime_seconds,
            "external_api_calls": 0 if mode == "offline-demo" else "bounded live requests (cached test scores; batched LOFO)",
            "external_tokens": 0 if mode == "offline-demo" else None,
            "api_credits_before": credits_before,
            "api_credits_after": credits_after,
            "api_credits_spent": credits_spent,
            "offline_model_fit": (
                "1x HistGradientBoostingClassifier on 1,050 train rows + Platt calibration on 225 validation rows"
                if mode == "offline-demo"
                else "1x TabPFN-4 (v4_default) fit on 1,050 train rows + Platt calibration on 225 validation rows"
            ),
            "tool_scope": "door08 0dte horizon; 26 PIT features; 225 test rows scored",
        },
    }

    results_dir = DOOR_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = choose_metrics_path(results_dir, mode)
    out_path.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    if not quiet:
        pm = models[primary_key]
        print("[door10] mode=%s engine=%s runtime=%.2fs" % (execution_mode, tool.engine, runtime_seconds))
        print(
            "[door10] %s: ROC-AUC=%.4f PR-AUC=%.4f Brier=%.4f BSS=%+.4f LogLoss=%.4f ECE=%.4f (n=%d)"
            % (primary_key, pm["roc_auc"], pm["pr_auc"], pm["brier"], pm["bss"], pm["log_loss"], pm["ece"], pm["n"])
        )
        print("[door10] router accuracy=%.2f (%d/%d) | leakage catch=%.2f (%d/%d) | lookup max VIX match=%s | windows above %.2f=%d/%d" % (
            router_report["accuracy"], router_report["correct"], router_report["total"],
            eval_suite["kc_predictive_agent"]["leakage_catch_rate"],
            eval_suite["kc_predictive_agent"]["leakage_caught"],
            eval_suite["kc_predictive_agent"]["leakage_total"],
            lookup_check["match"], ACTION_THRESHOLD, above_threshold, len(windows)
        ))
        if mode == "live":
            print("[door10] api credits spent=%s" % credits_spent)
        print("[door10] metrics written: %s" % out_path.relative_to(DOOR_DIR))
    return metrics


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Door 10 Predictive Quant Agent benchmark (offline-demo or live).")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--offline-demo", action="store_true", help="Deterministic offline surrogate benchmark (default).")
    group.add_argument("--live", action="store_true", help="Use a real TabPFN-4 backend (tabpfn / tabpfn_client + TABPFN_API_KEY).")
    parser.add_argument("--quiet", action="store_true", help="Suppress the summary output.")
    args = parser.parse_args(argv)
    mode = "live" if args.live else "offline-demo"
    try:
        run_benchmark(mode=mode, quiet=args.quiet)
    except LiveBackendUnavailable as exc:
        print("[door10] ERROR: %s" % exc, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
