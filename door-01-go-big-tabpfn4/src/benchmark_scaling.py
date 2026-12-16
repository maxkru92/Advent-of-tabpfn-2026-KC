#!/usr/bin/env python3
"""Door 01 — Go Big with TabPFN-4: embargoed context-scaling benchmark.

Runs an embargoed context-scaling curve on the official chronological split of
``shared/datasets/door01_go_big.parquet`` and writes ``results/metrics.json``.

Two honest execution modes are supported:

* ``--offline-demo`` (default): deterministic, CPU-only benchmark on the real
  official splits. The TabPFN-4 arm is an explicitly labelled offline surrogate
  (a scikit-learn HistGradientBoosting classifier with NaN-native inputs and a
  calibration-oriented configuration); HistGradientBoosting and Logistic
  Regression are the baseline arms. No API key is needed.
* ``--live``: real TabPFN-4 inference through ``tabpfn-client >= 0.11.2``
  (``TabPFNClassifier(model_path="v4_default")``; loads the repo-root ``.env``
  via ``python-dotenv`` and reads ``TABPFN_TOKEN`` or ``TABPFN_API_KEY``). If
  the client or credential is missing the command exits with code 2; it never
  silently falls back to the surrogate. Live predictions are cached under
  ``results/live_cache.npz`` so charts and post-processing are reproducible
  without paying for a refit.

Additional analyses: session-cluster bootstrap over test sessions (1,000
replicates, NY-time sessions), a disjoint every-15th-bar sensitivity check
(14/15-bar target overlap), selective prediction (``|p - 0.5| >= tau``
coverage vs directional accuracy / Brier / ECE), and a recency-weighted
TabPFN-4 arm on the full 74,579-row eligible train context (exponential
session-age decay; half-life selected on validation only).

Protocol
--------
* Official ``split`` column only: train -> context, validation untouched,
  test evaluated once. No test-set tuning.
* Embargo: the final train session before validation and every train row
  within 15 minutes (15-bar label horizon) of the first validation timestamp
  are removed. Each context of size k is the k most recent eligible train rows
  in chronological order (no shuffle), so the context never overlaps the
  validation/test period.
* Regime proxy (fit on eligible train only): high-volatility / gamma-stress is
  the top quartile of a train-standardised composite of VIX level, 60-minute
  realized volatility and RTH range. Missing VIX values are median-imputed
  with the eligible-train median.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# Keep BLAS/OpenMP single-threaded: lower overhead and stable timings on CPU.
for _thread_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_thread_var, "1")

import numpy as np
import pandas as pd

try:  # package import
    from . import dataset_prep, live_client, metrics_stats
except ImportError:  # direct script execution
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import dataset_prep  # type: ignore
    import live_client  # type: ignore
    import metrics_stats  # type: ignore

# Backward-compatible re-exports of the split-out layers.
for _module in (live_client, metrics_stats, dataset_prep):
    for _name in _module.__all__:
        globals()[_name] = getattr(_module, _name)
del _module, _name

DEFAULT_METRICS_PATH = DOOR_DIR / "results" / "metrics.json"


REQUESTED_CONTEXT_SIZES: Tuple[int, ...] = (2000, 5000, 10000, 25000, 50000, 74969)


CONTEXT_LABELS: Dict[int, str] = {
    2000: "2k",
    5000: "5k",
    10000: "10k",
    25000: "25k",
    50000: "50k",
    74969: "full",
}


CLASSIC_SUBSAMPLE_LIMIT = 10000


RECENCY_HALF_LIFE_CANDIDATES: Tuple[float, ...] = (10.0, 30.0, 90.0)


RECENCY_ARM_SUFFIX = "_recency"


def resolve_metrics_path(target_dir: Path, mode: str) -> Path:
    """Keep a committed live metrics.json when an offline-demo check runs in-place."""
    metrics_path = Path(target_dir) / "metrics.json"
    if mode != "live" and metrics_path.is_file():
        try:
            existing = json.loads(metrics_path.read_text(encoding="utf-8"))
            if existing.get("meta", {}).get("live_tabpfn_used") is True:
                return Path(target_dir) / "metrics_offline_demo.json"
        except Exception:
            pass
    return metrics_path


def load_live_credential() -> Optional[str]:
    """Backward-compatible wrapper around live_client.load_live_credential."""
    return live_client.load_live_credential(REPO_ROOT)


def _make_live_tabpfn_classifier() -> Tuple[Any, str]:
    """Backward-compatible wrapper; honours a monkeypatched load_live_credential."""
    return live_client.make_live_tabpfn_classifier(seed=SEED, credential_loader=load_live_credential)


def build_arm_factories(
    mode: str, seed: int = SEED
) -> Tuple[Dict[str, Callable[[], Any]], Dict[str, Dict[str, Any]], str]:
    """Backward-compatible wrapper; honours a monkeypatched live classifier factory."""
    return live_client.build_arm_factories(
        mode, seed=seed, classifier_factory=_make_live_tabpfn_classifier
    )


def run_benchmark(
    mode: str = "offline_demo",
    out_dir: Optional[Path] = None,
    seed: int = SEED,
    quiet: bool = True,
) -> Dict[str, Any]:
    """Run the context-scaling benchmark and write ``metrics.json``."""
    if mode not in ("offline_demo", "live"):
        raise ValueError("mode must be 'offline_demo' or 'live'")
    target_dir = Path(out_dir) if out_dir is not None else (DOOR_DIR / "results")
    target_dir.mkdir(parents=True, exist_ok=True)
    # Validate the live backend eagerly so --live fails fast and clearly.
    factories, arms_meta, primary_arm_id = build_arm_factories(mode, seed)
    arm_order = [primary_arm_id, HGB_ARM_ID, LOGREG_ARM_ID]
    recency_arm_id = primary_arm_id + RECENCY_ARM_SUFFIX
    arms_meta[recency_arm_id] = dict(arms_meta[primary_arm_id])
    arms_meta[recency_arm_id]["display_name"] = arms_meta[primary_arm_id]["display_name"] + " · recency-weighted"
    arms_meta[recency_arm_id]["family"] = "primary_recency_variant"
    arms_meta[recency_arm_id]["sample_weight"] = (
        "Exponential session-age decay (half-life selected on validation only); weights normalised to mean 1."
    )
    live_cache = LivePredictionCache(target_dir) if mode == "live" else None
    live_state: Dict[str, Any] = {"new_calls": 0, "cache_hits": 0}
    test_probas: Dict[str, Dict[str, np.ndarray]] = {}
    context_refs: Dict[str, Dict[str, float]] = {}

    frame = load_dataset()
    train = frame[frame["split"] == "train"].copy()
    validation = frame[frame["split"] == "validation"].copy()
    test = frame[frame["split"] == "test"].copy()
    eligible, embargo_meta = apply_embargo(train, validation)
    proxy = fit_regime_proxy(eligible)

    X_test = test[list(FEATURE_COLUMNS)]
    y_test = test["target"].to_numpy(dtype=int)
    test_high = high_vol_mask(test, proxy)
    test_normal = ~test_high
    if test_high.sum() == 0 or test_normal.sum() == 0:
        raise RuntimeError("Regime proxy produced an empty test regime slice")
    latency_sample = X_test.iloc[: min(40, len(X_test))].reset_index(drop=True)

    results: List[Dict[str, Any]] = []
    reliability: Dict[str, Any] = {}

    for requested in REQUESTED_CONTEXT_SIZES:
        label = CONTEXT_LABELS[requested]
        ctx = sample_context(eligible, requested)
        actual_rows = int(len(ctx))
        ctx_high = high_vol_mask(ctx, proxy)
        ctx_normal = ~ctx_high
        y_ctx = ctx["target"].to_numpy(dtype=float)
        reference_overall = float(y_ctx.mean())
        reference_high = float(y_ctx[ctx_high].mean()) if ctx_high.any() else reference_overall
        reference_normal = float(y_ctx[ctx_normal].mean()) if ctx_normal.any() else reference_overall

        context_meta = {
            "label": label,
            "requested_rows": int(requested),
            "actual_rows": actual_rows,
            "is_full_context": label == "full",
            "first_timestamp_utc": _iso_z(ctx["ts_utc"].iloc[0]),
            "last_timestamp_utc": _iso_z(ctx["ts_utc"].iloc[-1]),
            "positive_rate": _r(reference_overall),
            "high_vol_rows": int(ctx_high.sum()),
            "normal_rows": int(ctx_normal.sum()),
        }

        arm_metrics: Dict[str, Any] = {}
        regime_metrics: Dict[str, Any] = {}
        if label in ("10k", "full"):
            test_probas[label] = {}
            context_refs[label] = {
                "overall": reference_overall,
                "high_volatility_stress": reference_high,
                "normal": reference_normal,
            }

        for arm_id in arm_order:
            if mode == "live" and arm_id == primary_arm_id:
                assert live_cache is not None
                proba, live_info = _live_fit_predict(
                    factories[arm_id],
                    ctx[list(FEATURE_COLUMNS)],
                    ctx["target"].to_numpy(dtype=int),
                    X_test,
                    live_cache,
                    "ctx_%s" % label,
                    None,
                    quiet,
                    live_state,
                )
                overall = compute_metrics(y_test, proba, reference_overall)
                predict_ms = float(live_info.get("predict_seconds") or 0.0) * 1000.0
                overall["inference_latency_ms"] = {
                    "unit": "ms",
                    "repeats": 1,
                    "p50": _r(predict_ms, 3),
                    "p99": _r(predict_ms, 3),
                    "batch_1000_rows_ms": None,
                    "measurement": (
                        "Wall-clock of the single full-test live API predict call (includes network); "
                        "repeated single-row probes skipped to avoid extra quota. p50 equals p99 because only one timed call."
                    ),
                }
            else:
                arm = factories[arm_id]()
                arm.fit(ctx[list(FEATURE_COLUMNS)], y_ctx)
                proba = np.asarray(arm.predict_positive_proba(X_test), dtype=float)
                overall = compute_metrics(y_test, proba, reference_overall)
                overall["inference_latency_ms"] = measure_latency(arm, latency_sample)
            high = compute_metrics(y_test[test_high], proba[test_high], reference_high)
            normal = compute_metrics(y_test[test_normal], proba[test_normal], reference_normal)
            arm_metrics[arm_id] = overall
            regime_metrics[arm_id] = {
                "high_volatility_stress": high,
                "normal": normal,
            }
            if label in ("10k", "full"):
                test_probas[label][arm_id] = proba
            if arm_id in (primary_arm_id, HGB_ARM_ID) and label in ("10k", "full"):
                reliability["%s::%s" % (arm_id, label)] = {
                    "arm_id": arm_id,
                    "context_label": label,
                    "regime": "high_volatility_stress",
                    "n": int(test_high.sum()),
                    "bins": reliability_bins(y_test[test_high], proba[test_high], n_bins=RELIABILITY_BINS),
                    "ece": high["ece"],
                    "brier": high["brier"],
                    "pr_auc": high["pr_auc"],
                }
            if not quiet:
                print(
                    "[door01] %-4s %-28s PR-AUC=%.4f Brier=%.4f BSS=%.4f ECE=%.4f"
                    % (label, arm_id, overall["pr_auc"], overall["brier"], overall["bss"], overall["ece"])
                )

        results.append(
            {
                "context": context_meta,
                "metrics": arm_metrics,
                "regime_metrics": regime_metrics,
            }
        )

    full_row = _find_result(results, "full")
    ten_row = _find_result(results, "10k")

    def _metric_deltas(left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for key in ("roc_auc", "pr_auc", "brier", "bss", "log_loss", "ece"):
            a = left.get(key)
            b = right.get(key)
            out["%s_delta" % key] = _r(a - b) if a is not None and b is not None else None
        return out

    # ------------------------------------------------------------------
    # Recency-weighted arm on the full legal 74,579-row eligible context
    # ------------------------------------------------------------------
    full_ctx = sample_context(eligible, 74969)
    X_full = full_ctx[list(FEATURE_COLUMNS)]
    y_full = full_ctx["target"].to_numpy(dtype=int)
    y_full_float = y_full.astype(float)
    full_high_mask = high_vol_mask(full_ctx, proxy)
    full_normal_mask = ~full_high_mask
    ref_full_overall = float(y_full_float.mean())
    ref_full_high = float(y_full_float[full_high_mask].mean()) if full_high_mask.any() else ref_full_overall
    ref_full_normal = float(y_full_float[full_normal_mask].mean()) if full_normal_mask.any() else ref_full_overall
    X_valid = validation[list(FEATURE_COLUMNS)]
    y_valid = validation["target"].to_numpy(dtype=int)
    y_valid_float = y_valid.astype(float)
    ref_valid = float(y_valid_float.mean())

    validation_results: List[Dict[str, Any]] = []
    if mode == "live":
        assert live_cache is not None
        val_unw_proba, _ = _live_fit_predict(
            factories[primary_arm_id], X_full, y_full, X_valid, live_cache,
            "recency_val_unweighted", None, quiet, live_state,
        )
    else:
        val_unw_arm = factories[primary_arm_id]()
        val_unw_arm.fit(X_full, y_full_float)
        val_unw_proba = np.asarray(val_unw_arm.predict_positive_proba(X_valid), dtype=float)
    val_unw_metrics = compute_metrics(y_valid_float, val_unw_proba, ref_valid)
    validation_results.append({
        "arm": "unweighted_full",
        "half_life_sessions": None,
        "selected": False,
        "brier": val_unw_metrics["brier"],
        "pr_auc": val_unw_metrics["pr_auc"],
        "roc_auc": val_unw_metrics["roc_auc"],
        "log_loss": val_unw_metrics["log_loss"],
        "ece": val_unw_metrics["ece"],
        "n": val_unw_metrics["n"],
    })

    candidate_weights: Dict[float, Tuple[np.ndarray, Dict[str, Any]]] = {}
    for half_life in RECENCY_HALF_LIFE_CANDIDATES:
        half_life_value = float(half_life)
        weights_hl, weight_summary = recency_weights(full_ctx, half_life_value)
        candidate_weights[half_life_value] = (weights_hl, weight_summary)
        if mode == "live":
            assert live_cache is not None
            val_proba_hl, _ = _live_fit_predict(
                factories[primary_arm_id], X_full, y_full, X_valid, live_cache,
                "recency_val_hl_%g" % half_life_value, weights_hl, quiet, live_state,
            )
        else:
            val_arm_hl = factories[primary_arm_id]()
            val_arm_hl.fit(X_full, y_full_float, sample_weight=weights_hl)
            val_proba_hl = np.asarray(val_arm_hl.predict_positive_proba(X_valid), dtype=float)
        metrics_hl = compute_metrics(y_valid_float, val_proba_hl, ref_valid)
        validation_results.append({
            "arm": "half_life_%g_sessions" % half_life_value,
            "half_life_sessions": half_life_value,
            "selected": False,
            "brier": metrics_hl["brier"],
            "pr_auc": metrics_hl["pr_auc"],
            "roc_auc": metrics_hl["roc_auc"],
            "log_loss": metrics_hl["log_loss"],
            "ece": metrics_hl["ece"],
            "n": metrics_hl["n"],
        })

    candidates_only = [row for row in validation_results if row["half_life_sessions"] is not None]
    best_candidate = min(
        candidates_only,
        key=lambda row: (float(row["brier"]), -float(row["half_life_sessions"])),
    )
    best_candidate["selected"] = True
    selected_half_life = float(best_candidate["half_life_sessions"])
    selected_weights, selected_weight_summary = candidate_weights[selected_half_life]

    if mode == "live":
        assert live_cache is not None
        recency_cache_key = "recency_test_hl_%g" % selected_half_life
        recency_test_proba, recency_live_info = _live_fit_predict(
            factories[primary_arm_id], X_full, y_full, X_test, live_cache,
            recency_cache_key, selected_weights, quiet, live_state,
        )
        recency_overall = compute_metrics(y_test, recency_test_proba, ref_full_overall)
        predict_ms = float(recency_live_info.get("predict_seconds") or 0.0) * 1000.0
        recency_overall["inference_latency_ms"] = {
            "unit": "ms",
            "repeats": 1,
            "p50": _r(predict_ms, 3),
            "p99": _r(predict_ms, 3),
            "batch_1000_rows_ms": None,
            "measurement": (
                "Wall-clock of the single full-test live API predict call (includes network); "
                "repeated single-row probes skipped to avoid extra quota. p50 equals p99 because only one timed call."
            ),
        }
    else:
        recency_cache_key = None
        recency_arm = factories[primary_arm_id]()
        recency_arm.fit(X_full, y_full_float, sample_weight=selected_weights)
        recency_test_proba = np.asarray(recency_arm.predict_positive_proba(X_test), dtype=float)
        recency_overall = compute_metrics(y_test, recency_test_proba, ref_full_overall)
        recency_overall["inference_latency_ms"] = measure_latency(recency_arm, latency_sample)

    recency_high = compute_metrics(y_test[test_high], recency_test_proba[test_high], ref_full_high)
    recency_normal = compute_metrics(y_test[test_normal], recency_test_proba[test_normal], ref_full_normal)
    reliability["%s::full_recency" % primary_arm_id] = {
        "arm_id": recency_arm_id,
        "context_label": "full_recency",
        "regime": "high_volatility_stress",
        "n": int(test_high.sum()),
        "bins": reliability_bins(y_test[test_high], recency_test_proba[test_high], n_bins=RELIABILITY_BINS),
        "ece": recency_high["ece"],
        "brier": recency_high["brier"],
        "pr_auc": recency_high["pr_auc"],
    }

    recency_block: Dict[str, Any] = {
        "arm_id": recency_arm_id,
        "display_name": arms_meta[recency_arm_id]["display_name"],
        "method": (
            "Exponential session-age decay sample_weight on the full 74,579-row eligible train context: "
            "w_i proportional to 0.5 ** (age_sessions_i / half_life_sessions), normalised to mean 1; "
            "age_sessions = number of eligible train sessions after the row's NY session (0 = most recent)."
        ),
        "selection_metric": "Validation Brier (lower is better); ties broken by larger half-life.",
        "half_life_candidates_sessions": [float(v) for v in RECENCY_HALF_LIFE_CANDIDATES],
        "validation_results": validation_results,
        "selected_half_life_sessions": selected_half_life,
        "selected_weight_summary": selected_weight_summary,
        "test_metrics": recency_overall,
        "regime_metrics": {
            "high_volatility_stress": recency_high,
            "normal": recency_normal,
        },
        "comparison_vs_unweighted_full": _metric_deltas(
            recency_overall, full_row["metrics"][primary_arm_id]
        ),
        "comparison_vs_10k": _metric_deltas(
            recency_overall, ten_row["metrics"][primary_arm_id]
        ),
        "live_cache_key": recency_cache_key,
    }

    # ------------------------------------------------------------------
    # Session-cluster bootstrap (test sessions, 1,000 replicates)
    # ------------------------------------------------------------------
    test_sessions_array = session_ids(test).to_numpy()
    boot_series: Dict[str, Dict[str, Any]] = {}

    def _add_boot(name: str, context_label: str, arm_id: str, proba: np.ndarray, ref: float) -> None:
        boot_series[name] = {
            "prob": proba,
            "reference_rate": float(ref),
            "context": context_label,
            "arm_id": arm_id,
        }

    if "10k" in test_probas:
        _add_boot("primary_10k", "10k", primary_arm_id, test_probas["10k"][primary_arm_id], context_refs["10k"]["overall"])
        _add_boot("hgb_10k", "10k", HGB_ARM_ID, test_probas["10k"][HGB_ARM_ID], context_refs["10k"]["overall"])
    _add_boot("primary_full", "full", primary_arm_id, test_probas["full"][primary_arm_id], context_refs["full"]["overall"])
    _add_boot("hgb_full", "full", HGB_ARM_ID, test_probas["full"][HGB_ARM_ID], context_refs["full"]["overall"])
    _add_boot("logreg_full", "full", LOGREG_ARM_ID, test_probas["full"][LOGREG_ARM_ID], context_refs["full"]["overall"])
    _add_boot("recency_full", "full_recency", recency_arm_id, recency_test_proba, ref_full_overall)
    bootstrap_block = session_cluster_bootstrap(
        y_test.astype(float),
        test_sessions_array,
        boot_series,
        n_replicates=BOOTSTRAP_REPLICATES,
        seed=BOOTSTRAP_SEED,
        deltas=[
            ("full_minus_10k", "primary_full", "primary_10k"),
            ("recency_minus_full", "recency_full", "primary_full"),
            ("primary_minus_hgb_full", "primary_full", "hgb_full"),
        ],
    )

    # ------------------------------------------------------------------
    # Disjoint step=15 sensitivity check (removes 14/15-bar overlap)
    # ------------------------------------------------------------------
    d_idx = disjoint_step15_indices(test, step=DISJOINT_STEP)
    disjoint_results: Dict[str, Any] = {}
    for label in ("10k", "full"):
        if label in test_probas:
            disjoint_results[label] = {
                arm_id: compute_metrics(
                    y_test[d_idx], proba[d_idx], context_refs[label]["overall"]
                )
                for arm_id, proba in test_probas[label].items()
            }
    disjoint_results["full_recency"] = {
        recency_arm_id: compute_metrics(y_test[d_idx], recency_test_proba[d_idx], ref_full_overall)
    }
    disjoint_block: Dict[str, Any] = {
        "step_bars": int(DISJOINT_STEP),
        "rule": (
            "First bar of each NY session plus every 15th bar within the session; non-overlapping "
            "15-bar forward-label windows."
        ),
        "n_rows": int(len(d_idx)),
        "n_sessions": int(len(np.unique(test_sessions_array[d_idx]))),
        "results": disjoint_results,
    }

    # ------------------------------------------------------------------
    # Selective prediction curves (coverage vs accuracy / Brier / ECE)
    # ------------------------------------------------------------------
    selective_block: Dict[str, Any] = {
        "definition": (
            "Retain test rows with |p - 0.5| >= tau; directional prediction = 1[p > 0.5] "
            "(p == 0.5 maps to 0); coverage = retained / 16,800; Brier and ECE computed on retained rows."
        ),
        "thresholds": [float(t) for t in SELECTIVE_THRESHOLDS],
        "curves": {},
    }
    for label in ("10k", "full"):
        if label in test_probas:
            selective_block["curves"][label] = {
                arm_id: selective_prediction_curve(y_test, proba, SELECTIVE_THRESHOLDS)
                for arm_id, proba in test_probas[label].items()
            }
    selective_block["curves"]["full_recency"] = {
        recency_arm_id: selective_prediction_curve(y_test, recency_test_proba, SELECTIVE_THRESHOLDS)
    }

    arms_for_tail = [
        (primary_arm_id, "tabpfn4"),
        (HGB_ARM_ID, "hist_gradient_boosting"),
        (LOGREG_ARM_ID, "logistic_regression"),
    ]
    tail_analysis: Dict[str, Any] = {
        "comparison": "10k classic subsample vs full embargoed context",
        "high_volatility_stress": {},
        "normal": {},
    }
    for arm_id, short in arms_for_tail:
        tail_analysis["high_volatility_stress"][short] = _tail_summary(
            results, arm_id, "high_volatility_stress", arm_id
        )
        tail_analysis["normal"][short] = _tail_summary(results, arm_id, "normal", arm_id)

    hi_head = tail_analysis["high_volatility_stress"]["tabpfn4"]
    headline = (
        "High-vol stress regime: 10k -> full context lifts %s PR-AUC from %s to %s and BSS from %s to %s, "
        "cuts Brier from %s to %s and ECE from %s to %s."
        % (
            arms_meta[primary_arm_id]["display_name"],
            hi_head.get("pr_auc_10k"),
            hi_head.get("pr_auc_full"),
            hi_head.get("bss_10k"),
            hi_head.get("bss_full"),
            hi_head.get("brier_10k"),
            hi_head.get("brier_full"),
            hi_head.get("ece_10k"),
            hi_head.get("ece_full"),
        )
    )
    headline += (
        " Recency-weighted full-context arm (half-life %g sessions selected on validation): high-vol PR-AUC %s, "
        "BSS %s, ECE %s (unweighted full: PR-AUC %s, BSS %s, ECE %s)."
        % (
            selected_half_life,
            recency_high.get("pr_auc"),
            recency_high.get("bss"),
            recency_high.get("ece"),
            full_row["regime_metrics"][primary_arm_id]["high_volatility_stress"].get("pr_auc"),
            full_row["regime_metrics"][primary_arm_id]["high_volatility_stress"].get("bss"),
            full_row["regime_metrics"][primary_arm_id]["high_volatility_stress"].get("ece"),
        )
    )
    tail_analysis["headline"] = headline

    live_api_block: Optional[Dict[str, Any]] = None
    if mode == "live" and live_cache is not None:
        used_keys = ["ctx_%s" % CONTEXT_LABELS[r] for r in REQUESTED_CONTEXT_SIZES]
        used_keys.append("recency_val_unweighted")
        used_keys.extend("recency_val_hl_%g" % float(hl) for hl in RECENCY_HALF_LIFE_CANDIDATES)
        used_keys.append("recency_test_hl_%g" % selected_half_life)
        calls: Dict[str, Any] = {}
        total_est = 0
        for key in used_keys:
            info = dict(live_cache.meta.get(key, {}))
            info.pop("cache_hit", None)
            calls[key] = info
            if info.get("estimated_cost_credits") is not None:
                total_est += int(info["estimated_cost_credits"])
        live_api_block = {
            "client": "tabpfn_client",
            "model_path": os.getenv("TABPFN_MODEL_PATH", "v4_default"),
            "cache_file": "live_cache.npz",
            "calls": calls,
            "estimated_credits_total_for_artifacts": int(total_est),
            "new_api_calls_this_run": int(live_state.get("new_calls", 0)),
            "cache_hits_this_run": int(live_state.get("cache_hits", 0)),
            "credit_cap": LIVE_CREDIT_CAP,
            "note": "Quota estimated with tabpfn_client.estimate_cost before each call; cached probabilities are reused on reruns.",
        }

    dataset_bytes = DATASET_PATH.read_bytes() if DATASET_PATH.is_file() else b""
    payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "door": "door-01-go-big-tabpfn4",
        "meta": {
            "execution_mode": "live" if mode == "live" else "offline_demo",
            "live_tabpfn_used": bool(mode == "live"),
            "tabpfn_arm_id": primary_arm_id,
            "tabpfn_engine_label": arms_meta[primary_arm_id]["display_name"],
            "offline_surrogate": bool(mode != "live"),
            "disclosure": (
                "Offline-demo benchmark on the real official splits using an explicit sklearn surrogate for "
                "the TabPFN-4 arm (not a live TabPFN-4 API result). Run with --live for real TabPFN-4 inference."
                if mode != "live"
                else (
                    "Live TabPFN-4 API inference via tabpfn-client (model_path=v4_default) on the official "
                    "chronological splits; predictions cached in results/live_cache.npz."
                )
            ),
            "seed": int(seed),
            "dataset": DATASET_REL,
            "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
            "split_policy": "Official chronological 70/15/15 split column; validation left untouched; test evaluated once.",
            "split_rows": {name: int((frame["split"] == name).sum()) for name in ("train", "validation", "test")},
            "features": list(FEATURE_COLUMNS),
            "feature_count": len(FEATURE_COLUMNS),
            "target": "target = 1 if ES close 15 bars ahead within the same RTH session is higher, else 0",
            "context_sizes_requested": [int(v) for v in REQUESTED_CONTEXT_SIZES],
            "classic_subsample_limit": CLASSIC_SUBSAMPLE_LIMIT,
            "tuning": (
                "Scaling and baseline hyperparameters fixed; recency half-life selected on validation only "
                "(lowest validation Brier); test split evaluated once and never used for selection."
            ),
            "determinism": (
                "Fixed seed; model fits/predictions deterministic in offline-demo. Live mode caches API predictions "
                "and per-call timing in results/live_cache.npz/.json; latency fields are measured wall-clock and "
                "vary across fresh fits."
            ),
        },
        "embargo": embargo_meta,
        "regime_proxy": dict(proxy, test_high_vol_rows=int(test_high.sum()), test_normal_rows=int(test_normal.sum()), test_high_vol_share=_r(float(test_high.mean()))),
        "arms": arms_meta,
        "results": results,
        "tail_subsample_analysis": tail_analysis,
        "reliability_high_vol": reliability,
        "recency_weighting": recency_block,
        "session_cluster_bootstrap": bootstrap_block,
        "disjoint_step15": disjoint_block,
        "selective_prediction": selective_block,
        "live_api": live_api_block,
    }

    metrics_path = resolve_metrics_path(target_dir, mode)
    tmp_path = metrics_path.with_name(metrics_path.name + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, metrics_path)

    if not quiet:
        try:
            shown = metrics_path.resolve().relative_to(REPO_ROOT).as_posix()
        except ValueError:
            shown = metrics_path.name
        print("[door01] wrote %s" % shown)
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Door 01 — embargoed context-scaling benchmark (offline-demo surrogate or live TabPFN-4)."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--live", action="store_true", help="Use real TabPFN-4 via tabpfn-client>=0.11.2 (model_path=v4_default; .env credential).")
    group.add_argument("--offline-demo", action="store_true", help="Seeded CPU-only offline-demo surrogate benchmark (default; preserves a committed live metrics.json).")
    parser.add_argument("--out-dir", default=None, help="Output directory for metrics.json (default: door-01-go-big-tabpfn4/results).")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output.")
    args = parser.parse_args(argv)
    mode = "live" if args.live else "offline_demo"
    started = time.perf_counter()
    try:
        payload = run_benchmark(mode=mode, out_dir=Path(args.out_dir) if args.out_dir else None, quiet=args.quiet)
    except RuntimeError as exc:
        print("[door01] ERROR: %s" % exc, file=sys.stderr)
        return 2
    elapsed = time.perf_counter() - started
    if not args.quiet:
        meta = payload["meta"]
        print("[door01] mode=%s live_tabpfn_used=%s runtime=%.2fs" % (meta["execution_mode"], meta["live_tabpfn_used"], elapsed))
        print("[door01] %s" % payload["tail_subsample_analysis"]["headline"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
