#!/usr/bin/env python3
"""Door 03 — Track B "In the Wild": fail-closed autofit modelling loop.

Runs a 5-round iterative modelling loop on the official Door 15 chronological
split (train 2,915 / validation 625 / test 624):

  R0 Naive Baseline (logistic regression on raw PIT features)
  R1 TabPFN-4 Raw Features (live adapter / offline demo surrogate)
  R2 Domain Feature Engineering (cross-tenor slope, VRP z-score, curvature,
     VIX butterfly, RV acceleration; train-only median imputation, the R3
     ablation baseline)
  R3 Native-NaN Preservation (same engineered features, native NaN handling)
  R4 Caruana Greedy Forward Ensemble Selection (20 iterations with replacement
     on held-out validation predictions over the validated TabPFN-4 variants
     plus LightGBM and logistic regression)

Fail-closed data gate checks schema, NaN drift against MANIFEST.json, PIT
timestamps, target/split contracts for Door 15 and the Door 08 native-NaN
contract before any model runs. The OOS deployment gate promotes a round only
when validation Brier AND validation PR-AUC both beat the current champion.

Modes
-----
--offline-demo (default)  seeded, <15s. Uses the sklearn surrogate
                          "TabPFN-4 · offline demo"; clearly labelled in every
                          output. Never claims live API results. When a live
                          metrics.json is already present, offline outputs go
                          to results/metrics_offline_demo.json instead.
--live                    real TabPFN-4 via ``tabpfn-client >= 0.11.2``
                          (``model_path="v4_default"``, auth from ignored
                          repo-root ``.env`` / TABPFN_TOKEN); exits non-zero if
                          no real backend or credential is available.

Outputs (default ``results/``): ``metrics.json`` and
``autofit_session_report.json``. No wall-clock timestamps are written.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

for _thread_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thread_var, "1")

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

try:  # package import (python3 -m src.autofit_pipeline from the door folder)
    from . import model_adapter as ma
except ImportError:  # direct script execution
    _DOOR_DIR_IMPORT = Path(__file__).resolve().parents[1]
    if str(_DOOR_DIR_IMPORT) not in sys.path:
        sys.path.insert(0, str(_DOOR_DIR_IMPORT))
    import model_adapter as ma  # type: ignore

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
DOOR15_REL = "shared/datasets/door15_rel_vol_regime.parquet"
DOOR08_REL = "shared/datasets/door08_tabpfn4_thinking.parquet"
MANIFEST_REL = "shared/datasets/MANIFEST.json"
DEFAULT_DOOR15 = REPO_ROOT / DOOR15_REL
DEFAULT_DOOR08 = REPO_ROOT / DOOR08_REL
DEFAULT_MANIFEST = REPO_ROOT / MANIFEST_REL
DEFAULT_OUT_DIR = DOOR_DIR / "results"

SEED = 42
SPLITS = ("train", "validation", "test")
NAN_DRIFT_TOLERANCE = 0.015
PIT_AS_OF = pd.Timestamp("2026-09-18 16:00:00+00:00")
DOMAIN_FEATURES = ("slope_3m_9d", "vrp_z", "ts_curvature", "vix_butterfly", "rv_accel_4_24")
GATE_RULE = "deploy only if validation Brier < champion validation Brier AND validation PR-AUC > champion validation PR-AUC"
DRY_RUN_DISCLAIMER = (
    "Offline-demo research output on the official shared dataset split; not investment advice."
)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _sanitize(value: Any) -> Any:
    """Recursively make values strict-JSON safe (no NaN/Inf, no numpy types)."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "tolist"):
        return _sanitize(value.tolist())
    if hasattr(value, "item"):
        return _sanitize(value.item())
    return str(value)


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    text = json.dumps(_sanitize(payload), indent=2, allow_nan=False) + "\n"
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Fail-closed data gate
# ---------------------------------------------------------------------------


class DataGateError(RuntimeError):
    """Raised when the fail-closed data gate rejects any input contract."""

    def __init__(self, reasons: Sequence[str]):
        self.reasons = list(reasons)
        super().__init__(
            "Fail-closed data gate rejected input (%d issue(s)): %s"
            % (len(self.reasons), "; ".join(self.reasons))
        )


def load_reference(manifest_path: Path = DEFAULT_MANIFEST) -> Dict[str, Dict[str, Any]]:
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    return {entry["id"]: entry for entry in payload.get("datasets", [])}


def _nan_drift(
    df: pd.DataFrame,
    dataset_id: str,
    reference: Dict[str, Dict[str, Any]],
    features: Sequence[str],
    reasons: List[str],
) -> Tuple[float, Optional[str]]:
    ref_entry = reference.get(dataset_id)
    if ref_entry is None:
        reasons.append("%s: schema drift — reference contract missing from MANIFEST.json" % dataset_id)
        return 0.0, None
    expected = ref_entry.get("missing_fraction_by_feature", {})
    max_drift = 0.0
    worst: Optional[str] = None
    for feature in features:
        if feature not in df.columns:
            continue
        if feature not in expected:
            reasons.append("%s: NaN drift — no reference fraction for %s" % (dataset_id, feature))
            continue
        actual = float(df[feature].isna().mean())
        reference_fraction = float(expected[feature])
        drift = abs(actual - reference_fraction)
        if drift > max_drift:
            max_drift, worst = drift, feature
        if drift > NAN_DRIFT_TOLERANCE:
            reasons.append(
                "%s: NaN drift for %s — actual %.4f vs reference %.4f (tolerance %.3f)"
                % (dataset_id, feature, actual, reference_fraction, NAN_DRIFT_TOLERANCE)
            )
    return round(max_drift, 6), worst


def _check_door15(df: pd.DataFrame, reference: Dict[str, Dict[str, Any]]) -> Tuple[Dict[str, Any], List[str]]:
    reasons: List[str] = []
    ref = reference.get("door15_rel_vol_regime")
    if ref is None:
        return {}, ["door15: schema drift — reference contract missing from MANIFEST.json"]
    if not isinstance(df, pd.DataFrame) or df.empty:
        return {}, ["door15: empty dataset"]

    meta_cols = list(ref.get("meta_columns", []))
    features = list(ref.get("features", []))
    expected = set(meta_cols) | set(features) | {"target", "split"}
    missing = sorted(expected - set(df.columns))
    extra = sorted(set(df.columns) - expected)
    if missing:
        reasons.append("door15: schema drift — missing columns: %s" % ", ".join(missing))
    if extra:
        reasons.append("door15: schema drift — unexpected columns: %s" % ", ".join(extra))

    present_features = [f for f in features if f in df.columns]
    non_numeric = [f for f in present_features if not pd.api.types.is_numeric_dtype(df[f])]
    if non_numeric:
        reasons.append("door15: schema drift — non-numeric feature columns: %s" % ", ".join(non_numeric))

    if "target" in df.columns:
        target = pd.to_numeric(df["target"], errors="coerce")
        if target.isna().any():
            reasons.append("door15: target contract violated — NaN or non-numeric target values")
        elif not set(target.unique().tolist()).issubset({0, 1}):
            reasons.append("door15: target contract violated — target must be binary {0, 1}")
    if "split" in df.columns:
        split_values = set(df["split"].dropna().astype(str).unique().tolist())
        if split_values != set(SPLITS) or df["split"].isna().any():
            reasons.append(
                "door15: split contract violated — expected exactly %s, got %s"
                % (list(SPLITS), sorted(split_values))
            )
        else:
            counts = df["split"].value_counts()
            for split in SPLITS:
                if int(counts.get(split, 0)) == 0:
                    reasons.append("door15: split contract violated — empty split %s" % split)

    ts_summary: Dict[str, Any] = {}
    if "ts_utc" in df.columns:
        ts = df["ts_utc"]
        if not pd.api.types.is_datetime64_any_dtype(ts):
            reasons.append("door15: PIT violation — ts_utc is not datetime64")
        else:
            if ts.isna().any():
                reasons.append("door15: PIT violation — NaT timestamps present")
            tz = getattr(ts.dt, "tz", None)
            if tz is None or str(tz) not in ("UTC", "utc"):
                reasons.append("door15: PIT violation — ts_utc must be timezone-aware UTC")
            if bool(ts.duplicated().any()):
                reasons.append(
                    "door15: PIT violation — %d duplicate timestamp(s)" % int(ts.duplicated().sum())
                )
            if not bool(ts.is_monotonic_increasing):
                reasons.append("door15: PIT violation — ts_utc is not monotonically increasing")
            if ts.notna().any() and ts.max() > PIT_AS_OF:
                reasons.append(
                    "door15: PIT violation — timestamp %s is after the declared as-of bound %s"
                    % (ts.max().isoformat(), PIT_AS_OF.isoformat())
                )
            if "split" in df.columns and not reasons:
                train_ts = df.loc[df["split"] == "train", "ts_utc"]
                val_ts = df.loc[df["split"] == "validation", "ts_utc"]
                test_ts = df.loc[df["split"] == "test", "ts_utc"]
                if not (len(train_ts) and len(val_ts) and len(test_ts)):
                    reasons.append("door15: PIT violation — cannot verify chronological split blocks")
                elif not (
                    train_ts.max() < val_ts.min()
                    and val_ts.max() < test_ts.min()
                    and train_ts.is_monotonic_increasing
                    and val_ts.is_monotonic_increasing
                    and test_ts.is_monotonic_increasing
                ):
                    reasons.append("door15: PIT violation — split blocks are not chronological")
            ts_summary = {
                "timestamp_min": ts.min().isoformat() if ts.notna().any() else None,
                "timestamp_max": ts.max().isoformat() if ts.notna().any() else None,
                "monotonic_increasing": bool(ts.is_monotonic_increasing),
                "duplicate_timestamps": int(ts.duplicated().sum()),
                "as_of_bound": PIT_AS_OF.isoformat(),
            }

    max_drift, worst_feature = _nan_drift(df, "door15_rel_vol_regime", reference, present_features, reasons)
    split_counts = (
        {split: int((df["split"] == split).sum()) for split in SPLITS} if "split" in df.columns else {}
    )
    summary = {
        "dataset_id": "door15_rel_vol_regime",
        "path": DOOR15_REL,
        "rows": int(len(df)),
        "features": len(features),
        "split_counts": split_counts,
        "max_nan_drift": max_drift,
        "worst_nan_drift_feature": worst_feature,
        "checks": [
            "schema_exact_columns",
            "numeric_feature_dtypes",
            "binary_target_no_nan",
            "official_split_labels",
            "pit_timestamps_monotonic_unique_chronological",
            "nan_drift_vs_manifest",
        ],
    }
    summary.update(ts_summary)
    return summary, reasons


def _check_door08(df: pd.DataFrame, reference: Dict[str, Dict[str, Any]]) -> Tuple[Dict[str, Any], List[str]]:
    reasons: List[str] = []
    ref = reference.get("door08_tabpfn4_thinking")
    if ref is None:
        return {}, ["door08: schema drift — reference contract missing from MANIFEST.json"]
    if not isinstance(df, pd.DataFrame) or df.empty:
        return {}, ["door08: empty dataset"]

    meta_cols = list(ref.get("meta_columns", []))
    features = list(ref.get("features", []))
    expected = set(meta_cols) | set(features) | {"target", "split"}
    missing = sorted(expected - set(df.columns))
    extra = sorted(set(df.columns) - expected)
    if missing:
        reasons.append("door08: schema drift — missing columns: %s" % ", ".join(missing))
    if extra:
        reasons.append("door08: schema drift — unexpected columns: %s" % ", ".join(extra))
    present_features = [f for f in features if f in df.columns]
    non_numeric = [f for f in present_features if not pd.api.types.is_numeric_dtype(df[f])]
    if non_numeric:
        reasons.append("door08: schema drift — non-numeric feature columns: %s" % ", ".join(non_numeric))

    if "target" in df.columns:
        target = pd.to_numeric(df["target"], errors="coerce")
        if target.isna().any() or not set(target.unique().tolist()).issubset({0, 1}):
            reasons.append("door08: target contract violated — target must be binary {0, 1} without NaN")
    if "split" in df.columns:
        split_values = set(df["split"].dropna().astype(str).unique().tolist())
        if split_values != set(SPLITS) or df["split"].isna().any():
            reasons.append(
                "door08: split contract violated — expected exactly %s, got %s"
                % (list(SPLITS), sorted(split_values))
            )

    contexts: List[str] = []
    if all(col in df.columns for col in ("context", "row_order", "split")):
        if df[["context", "row_order", "split"]].isna().any().any():
            reasons.append("door08: PIT violation — NaN in context / row_order / split")
        else:
            contexts = sorted(df["context"].astype(str).unique().tolist())
            for context in contexts:
                sub = df[df["context"].astype(str) == context]
                order = pd.to_numeric(sub["row_order"], errors="coerce")
                if order.isna().any() or not np.allclose(order.to_numpy(), np.arange(len(sub))):
                    reasons.append("door08: PIT violation — row_order is not contiguous 0..n-1 for %s" % context)
                    break
                try:
                    t_max = order[sub["split"] == "train"].max()
                    v = order[sub["split"] == "validation"]
                    t = order[sub["split"] == "test"]
                    if not (len(v) and len(t)) or not (t_max < v.min() and v.max() < t.min()):
                        reasons.append("door08: PIT violation — split blocks not chronological for %s" % context)
                        break
                except Exception:
                    reasons.append("door08: PIT violation — missing split block for %s" % context)
                    break
    else:
        reasons.append("door08: schema drift — context / row_order / split columns required")

    max_drift, worst_feature = _nan_drift(df, "door08_tabpfn4_thinking", reference, present_features, reasons)
    ref_missing = ref.get("missing_fraction_by_feature", {})
    contract_all_missing = sorted(
        feature for feature in present_features if float(ref_missing.get(feature, 0.0)) >= 0.999
    )
    for feature in contract_all_missing:
        if float(df[feature].isna().mean()) < 0.999:
            reasons.append(
                "door08: NaN drift — contract feature %s must stay fully missing (PIT_ONLY_NO_LOOK_AHEAD)"
                % feature
            )
    summary = {
        "dataset_id": "door08_tabpfn4_thinking",
        "path": DOOR08_REL,
        "rows": int(len(df)),
        "features": len(features),
        "contexts": len(contexts),
        "split_counts": {split: int((df["split"] == split).sum()) for split in SPLITS}
        if "split" in df.columns
        else {},
        "max_nan_drift": max_drift,
        "worst_nan_drift_feature": worst_feature,
        "native_nan_contract_features": contract_all_missing,
        "checks": [
            "schema_exact_columns",
            "numeric_feature_dtypes",
            "binary_target_no_nan",
            "official_split_labels",
            "context_row_order_pit",
            "nan_drift_vs_manifest",
            "native_nan_contract_preserved",
        ],
    }
    return summary, reasons


def run_data_gate(
    door15: pd.DataFrame,
    door08: pd.DataFrame,
    reference: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Validate both datasets; raise ``DataGateError`` with every reason found."""
    ref = reference if reference is not None else load_reference()
    summary15, reasons15 = _check_door15(door15, ref)
    summary08, reasons08 = _check_door08(door08, ref)
    reasons = reasons15 + reasons08
    if reasons:
        raise DataGateError(reasons)
    return {
        "status": "passed",
        "policy": "fail_closed",
        "reference": MANIFEST_REL,
        "nan_drift_tolerance": NAN_DRIFT_TOLERANCE,
        "checked_before_every_run": True,
        "door15": summary15,
        "door08": summary08,
    }


# ---------------------------------------------------------------------------
# Metrics and domain features
# ---------------------------------------------------------------------------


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


def fit_domain_stats(train_df: pd.DataFrame) -> Dict[str, Any]:
    """Fit VRP z-score statistics on the training split only (PIT discipline)."""
    ratio = pd.to_numeric(train_df["iv_rv_ratio"], errors="coerce")
    mean = float(ratio.mean())
    std = float(ratio.std(ddof=0))
    if not math.isfinite(std) or std <= 0:
        std = 1.0
    return {
        "iv_rv_ratio_mean": mean,
        "iv_rv_ratio_std": std,
        "fit_rows": int(len(train_df)),
        "fit_split": "train",
    }


def transform_domain_features(df: pd.DataFrame, stats: Dict[str, Any]) -> pd.DataFrame:
    """Add five strictly backward-looking PIT features from the same row only."""
    out = df.copy()
    vix = pd.to_numeric(out["vix"], errors="coerce")
    vix9d = pd.to_numeric(out["vix9d"], errors="coerce")
    vix3m = pd.to_numeric(out["vix3m"], errors="coerce")
    ratio = pd.to_numeric(out["iv_rv_ratio"], errors="coerce")
    rv4 = pd.to_numeric(out["rv_4h"], errors="coerce")
    rv24 = pd.to_numeric(out["rv_24h"], errors="coerce")
    out["slope_3m_9d"] = vix3m - vix9d
    out["vrp_z"] = (ratio - float(stats["iv_rv_ratio_mean"])) / float(stats["iv_rv_ratio_std"] or 1.0)
    denom = vix.where(vix > 0)
    out["ts_curvature"] = (vix3m - 2.0 * vix + vix9d) / denom
    out["vix_butterfly"] = vix - 0.5 * (vix9d + vix3m)
    out["rv_accel_4_24"] = rv4 / rv24.where(rv24 > 0)
    return out


# ---------------------------------------------------------------------------
# Gate, threshold and driver helpers
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Model wrappers
# ---------------------------------------------------------------------------


class _ImputedModel:
    """Train-only median imputation wrapper around a model adapter."""

    def __init__(self, base: Any):
        self.base = base
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)

    def fit(self, X: Any, y: Any) -> "_ImputedModel":
        self.base.fit(self.imputer.fit_transform(X), y)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.base.predict_proba(self.imputer.transform(X))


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


def _predict_pair(model: Any, X_first: Any, X_second: Any, mode: str) -> Tuple[np.ndarray, np.ndarray]:
    """Predict two compatible frames; live mode uses one API call to save quota."""
    if mode == "live":
        if isinstance(X_first, pd.DataFrame) and isinstance(X_second, pd.DataFrame):
            combined = pd.concat([X_first, X_second], axis=0)
            prob = ma.predict_positive_proba(model, combined)
        else:
            combined_np = np.concatenate([np.asarray(X_first), np.asarray(X_second)], axis=0)
            prob = ma.predict_positive_proba(model, combined_np)
        cut = len(X_first)
        return prob[:cut], prob[cut:]
    return ma.predict_positive_proba(model, X_first), ma.predict_positive_proba(model, X_second)


def _build_gbdt(seed: int = SEED) -> Any:
    """LightGBM on native-NaN engineered features (HistGB fallback if unavailable)."""
    try:
        from lightgbm import LGBMClassifier  # type: ignore

        return LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=1,
            deterministic=True,
            force_col_wise=True,
            verbose=-1,
        )
    except Exception:
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=seed,
        )


# ---------------------------------------------------------------------------
# Supporting Door 08 native-NaN benchmark
# ---------------------------------------------------------------------------


def run_door08_nan_benchmark(
    df08: pd.DataFrame,
    ds_ref: Dict[str, Any],
    seed: int = SEED,
    mode: str = "offline-demo",
) -> Dict[str, Any]:
    """Supporting robustness check: native NaN vs median imputation + indicators on Door 08."""
    features = list(ds_ref["features"])
    train = df08[df08["split"] == "train"]
    val = df08[df08["split"] == "validation"]
    test = df08[df08["split"] == "test"]
    y_train = train["target"].astype(int).to_numpy()
    y_val = val["target"].astype(int).to_numpy()
    y_test = test["target"].astype(int).to_numpy()
    train_rate = float(y_train.mean())

    native = ma.make_tabpfn4(mode, seed).fit(train[features], y_train)
    native_p_val, native_p_test = _predict_pair(native, val[features], test[features], mode)
    native_val = compute_binary_metrics(y_val, native_p_val, train_rate)
    native_test = compute_binary_metrics(y_test, native_p_test, train_rate)

    imputer = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    X_train_imp = imputer.fit_transform(train[features].astype(float))
    X_val_imp = imputer.transform(val[features].astype(float))
    X_test_imp = imputer.transform(test[features].astype(float))
    imputed = ma.make_tabpfn4(mode, seed).fit(X_train_imp, y_train)
    imputed_p_val, imputed_p_test = _predict_pair(imputed, X_val_imp, X_test_imp, mode)
    imputed_val = compute_binary_metrics(y_val, imputed_p_val, train_rate)
    imputed_test = compute_binary_metrics(y_test, imputed_p_test, train_rate)

    all_missing = sorted(f for f in features if float(train[f].isna().mean()) >= 0.999)
    brier_better = native_val["brier"] < imputed_val["brier"]
    pr_better = native_val["pr_auc"] > imputed_val["pr_auc"]
    if brier_better and pr_better:
        interpretation = (
            "Native NaN preservation beat median imputation + missing indicators on BOTH validation "
            "Brier and validation PR-AUC in this supporting Door 08 check."
        )
    else:
        interpretation = (
            "Native NaN preservation did NOT beat median imputation + missing indicators on both "
            "validation metrics (honest result); the main Door 15 gate is unaffected."
        )
    return {
        "dataset": DOOR08_REL,
        "rows": int(len(df08)),
        "features": len(features),
        "native_nan_features_fully_missing": all_missing,
        "execution_mode": mode,
        "metrics_engine": "tabpfn4_live" if mode == "live" else "tabpfn4_offline_surrogate",
        "calibration_reference": "train prevalence climatology",
        "native_nan": {"validation": native_val, "test": native_test},
        "median_imputation_with_indicators": {"validation": imputed_val, "test": imputed_test},
        "native_nan_wins_validation_brier": bool(brier_better),
        "native_nan_wins_validation_pr_auc": bool(pr_better),
        "interpretation": interpretation,
    }


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def run_pipeline(
    mode: str = "offline-demo",
    out_dir: Optional[Path] = None,
    door15_path: Optional[Path] = None,
    door08_path: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
    force_offline_write: bool = False,
) -> Dict[str, Any]:
    """Run the fail-closed autofit loop and write metrics/report JSON files."""
    if mode not in ("offline-demo", "live"):
        raise ValueError("mode must be 'offline-demo' or 'live', got %r" % (mode,))
    if mode == "live":
        ma.load_live_tabpfn_class()  # fail fast before touching the data gate

    target_out = Path(out_dir) if out_dir is not None else DEFAULT_OUT_DIR
    target_metrics_path = target_out / "metrics.json"
    target_report_path = target_out / "autofit_session_report.json"
    live_metrics_preserved = False
    if mode == "offline-demo" and not force_offline_write and target_metrics_path.is_file():
        try:
            existing_meta = json.loads(target_metrics_path.read_text(encoding="utf-8")).get("meta", {})
            if bool(existing_meta.get("live_tabpfn_used")):
                target_metrics_path = target_out / "metrics_offline_demo.json"
                target_report_path = target_out / "autofit_session_report_offline_demo.json"
                live_metrics_preserved = True
        except Exception:
            pass
    output_files = {
        "metrics": target_metrics_path.name,
        "report": target_report_path.name,
        "live_metrics_preserved": bool(live_metrics_preserved),
    }
    df15 = pd.read_parquet(door15_path or DEFAULT_DOOR15)
    df08 = pd.read_parquet(door08_path or DEFAULT_DOOR08)
    reference = load_reference(manifest_path or DEFAULT_MANIFEST)
    gate_summary = run_data_gate(df15, df08, reference=reference)

    ds15_ref = reference["door15_rel_vol_regime"]
    ds08_ref = reference["door08_tabpfn4_thinking"]
    raw_features = list(ds15_ref["features"])
    engineered_features = raw_features + list(DOMAIN_FEATURES)

    train_df = df15[df15["split"] == "train"].copy()
    val_df = df15[df15["split"] == "validation"].copy()
    test_df = df15[df15["split"] == "test"].copy()
    y_train = train_df["target"].astype(int).to_numpy()
    y_val = val_df["target"].astype(int).to_numpy()
    y_test = test_df["target"].astype(int).to_numpy()
    train_rate = float(y_train.mean())

    X_train_raw = train_df[raw_features]
    X_val_raw = val_df[raw_features]
    X_test_raw = test_df[raw_features]

    domain_stats = fit_domain_stats(train_df)
    train_eng = transform_domain_features(train_df, domain_stats)
    val_eng = transform_domain_features(val_df, domain_stats)
    test_eng = transform_domain_features(test_df, domain_stats)
    X_train_eng_native = train_eng[engineered_features]
    X_val_eng_native = val_eng[engineered_features]
    X_test_eng_native = test_eng[engineered_features]

    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    X_train_eng_imputed = pd.DataFrame(
        imputer.fit_transform(X_train_eng_native),
        columns=engineered_features,
        index=X_train_eng_native.index,
    )
    X_val_eng_imputed = pd.DataFrame(
        imputer.transform(X_val_eng_native), columns=engineered_features, index=X_val_eng_native.index
    )
    X_test_eng_imputed = pd.DataFrame(
        imputer.transform(X_test_eng_native), columns=engineered_features, index=X_test_eng_native.index
    )

    tab_adapter = ma.make_tabpfn4(mode, SEED)
    tab_engine = tab_adapter.engine_name
    tab_display = tab_adapter.display_name
    live_used = mode == "live"

    metrics_records: List[Dict[str, Any]] = []
    rounds_report: List[Dict[str, Any]] = []
    champion_id: Optional[str] = None
    champion_val: Optional[Dict[str, Any]] = None
    champion_ctx: Dict[str, Any] = {}

    def register_round(
        round_id: str,
        name: str,
        short_label: str,
        description: str,
        engine: str,
        display_name: str,
        feature_set: str,
        val_metrics: Dict[str, Any],
        test_metrics: Dict[str, Any],
        model: Any,
        X_val_used: pd.DataFrame,
        X_test_used: pd.DataFrame,
        p_val: np.ndarray,
        p_test: np.ndarray,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        nonlocal champion_id, champion_val, champion_ctx
        if champion_id is None:
            gate: Dict[str, Any] = {
                "rule": GATE_RULE,
                "compared_to": None,
                "brier_delta": None,
                "pr_auc_delta": None,
                "passed": True,
                "seed_champion": True,
                "champion_after": round_id,
            }
            becomes = True
        else:
            candidate_gate = evaluate_deployment_gate(val_metrics, champion_val or {})
            gate = {
                "rule": GATE_RULE,
                "compared_to": champion_id,
                "brier_delta": candidate_gate["brier_delta"],
                "pr_auc_delta": candidate_gate["pr_auc_delta"],
                "passed": candidate_gate["passed"],
                "seed_champion": False,
                "champion_after": round_id if candidate_gate["passed"] else champion_id,
            }
            becomes = bool(candidate_gate["passed"])

        entry: Dict[str, Any] = {
            "round_id": round_id,
            "name": name,
            "short_label": short_label,
            "description": description,
            "engine": engine,
            "display_name": display_name,
            "feature_set": feature_set,
            "feature_count": int(len(X_val_used.columns)),
            "validation": val_metrics,
            "test": test_metrics,
            "gate": gate,
            "becomes_champion": bool(becomes),
        }
        if extra:
            entry.update(extra)
        rounds_report.append(entry)
        record: Dict[str, Any] = {
            "round_id": round_id,
            "name": name,
            "short_label": short_label,
            "engine": engine,
            "display_name": display_name,
            "feature_set": feature_set,
            "feature_count": int(len(X_val_used.columns)),
            "validation": val_metrics,
            "test": test_metrics,
            "gate": gate,
            "becomes_champion": bool(becomes),
        }
        if extra:
            record.update(extra)
        metrics_records.append(record)
        if becomes:
            champion_id = round_id
            champion_val = val_metrics
            champion_ctx = {
                "round_id": round_id,
                "model": model,
                "X_val": X_val_used,
                "X_test": X_test_used,
                "p_val": p_val,
                "p_test": p_test,
            }

    # R0 — Naive baseline: logistic regression on raw features
    r0_model = ma.build_logistic_pipeline(SEED)
    r0_model.fit(X_train_raw, y_train)
    r0_p_val = ma.predict_positive_proba(r0_model, X_val_raw)
    r0_p_test = ma.predict_positive_proba(r0_model, X_test_raw)
    register_round(
        "R0",
        "Naive Baseline",
        "R0 Naive",
        "Naive logistic regression baseline on the 21 raw PIT features with train-only median imputation.",
        "logistic_regression_baseline",
        "Logistic Regression baseline",
        "raw_21",
        compute_binary_metrics(y_val, r0_p_val, train_rate),
        compute_binary_metrics(y_test, r0_p_test, train_rate),
        r0_model,
        X_val_raw,
        X_test_raw,
        r0_p_val,
        r0_p_test,
    )

    # R1 — TabPFN-4 raw features (native NaN)
    r1_model = ma.make_tabpfn4(mode, SEED)
    r1_model.fit(X_train_raw, y_train)
    r1_p_val, r1_p_test = _predict_pair(r1_model, X_val_raw, X_test_raw, mode)
    register_round(
        "R1",
        "TabPFN-4 Raw Features",
        "R1 Raw",
        "TabPFN-4 path on the 21 raw PIT features with native NaN preservation.",
        tab_engine,
        tab_display,
        "raw_21_native_nan",
        compute_binary_metrics(y_val, r1_p_val, train_rate),
        compute_binary_metrics(y_test, r1_p_test, train_rate),
        r1_model,
        X_val_raw,
        X_test_raw,
        r1_p_val,
        r1_p_test,
    )

    # R2 — Domain feature engineering (train-only median imputation baseline for R3)
    r2_model = _ImputedModel(ma.make_tabpfn4(mode, SEED))
    r2_model.fit(X_train_eng_native, y_train)
    r2_p_val, r2_p_test = _predict_pair(r2_model, X_val_eng_native, X_test_eng_native, mode)
    r2_val = compute_binary_metrics(y_val, r2_p_val, train_rate)
    r2_test = compute_binary_metrics(y_test, r2_p_test, train_rate)
    register_round(
        "R2",
        "Domain Feature Engineering",
        "R2 Domain FE",
        "Adds slope_3m_9d (VIX3M - VIX9D), vrp_z (train-fit IV/RV z-score), ts_curvature "
        "((VIX3M - 2*VIX + VIX9D) / VIX), vix_butterfly (VIX - 0.5*(VIX9D + VIX3M)) and "
        "rv_accel_4_24 (rv_4h / rv_24h); train-only median imputation (R3 ablation baseline).",
        tab_engine,
        tab_display,
        "raw_21+5_domain_imputed",
        r2_val,
        r2_test,
        r2_model,
        X_val_eng_native,
        X_test_eng_native,
        r2_p_val,
        r2_p_test,
    )

    # R3 — Native-NaN preservation on engineered features (ablation vs R2 imputation)
    r3_model = ma.make_tabpfn4(mode, SEED)
    r3_model.fit(X_train_eng_native, y_train)
    r3_p_val, r3_p_test = _predict_pair(r3_model, X_val_eng_native, X_test_eng_native, mode)
    r3_val = compute_binary_metrics(y_val, r3_p_val, train_rate)
    r3_test = compute_binary_metrics(y_test, r3_p_test, train_rate)
    register_round(
        "R3",
        "Native-NaN Preservation",
        "R3 Native NaN",
        "Same 26 engineered features with native NaN preservation (no imputation), contrasted with R2.",
        tab_engine,
        tab_display,
        "raw_21+5_domain_native_nan",
        r3_val,
        r3_test,
        r3_model,
        X_val_eng_native,
        X_test_eng_native,
        r3_p_val,
        r3_p_test,
        extra={
            "ablation_vs": "R2",
            "native_nan_validation_brier_delta": round(r3_val["brier"] - r2_val["brier"], 6),
            "native_nan_validation_pr_auc_delta": round(r3_val["pr_auc"] - r2_val["pr_auc"], 6),
        },
    )

    # R4 — Caruana greedy forward ensemble selection (20 iterations, with replacement)
    lgbm_member = _build_gbdt(SEED)
    lgbm_member.fit(X_train_eng_native, y_train)
    lgbm_p_val, lgbm_p_test = _predict_pair(lgbm_member, X_val_eng_native, X_test_eng_native, mode)
    logistic_domain_member = ma.build_logistic_pipeline(SEED)
    logistic_domain_member.fit(X_train_eng_imputed, y_train)
    logistic_domain_p_val, logistic_domain_p_test = _predict_pair(
        logistic_domain_member, X_val_eng_imputed, X_test_eng_imputed, mode
    )
    member_names = [
        "tabpfn4_raw_native",
        "tabpfn4_domain_imputed",
        "tabpfn4_domain_native",
        "logistic_raw",
        "lightgbm_domain_native",
        "logistic_domain_imputed",
    ]
    member_val: Dict[str, np.ndarray] = {
        "tabpfn4_raw_native": r1_p_val,
        "tabpfn4_domain_imputed": r2_p_val,
        "tabpfn4_domain_native": r3_p_val,
        "logistic_raw": r0_p_val,
        "lightgbm_domain_native": lgbm_p_val,
        "logistic_domain_imputed": logistic_domain_p_val,
    }
    member_test: Dict[str, np.ndarray] = {
        "tabpfn4_raw_native": r1_p_test,
        "tabpfn4_domain_imputed": r2_p_test,
        "tabpfn4_domain_native": r3_p_test,
        "logistic_raw": r0_p_test,
        "lightgbm_domain_native": lgbm_p_test,
        "logistic_domain_imputed": logistic_domain_p_test,
    }
    r4_model = GreedyEnsembleSelection(
        member_names=member_names, n_iterations=20, with_replacement=True, seed=SEED
    )
    r4_model.fit(member_val, y_val)
    r4_p_val = r4_model.predict(member_val)
    r4_p_test = r4_model.predict(member_test)
    r4_val = compute_binary_metrics(y_val, r4_p_val, train_rate)
    r4_test = compute_binary_metrics(y_test, r4_p_test, train_rate)
    ensemble_details = {
        "round": "R4",
        "method": "caruana_greedy_forward_with_replacement",
        "selection_split": "validation",
        "selection_metric": "brier",
        "n_iterations": int(r4_model.n_iterations),
        "with_replacement": True,
        "candidate_members": list(member_names),
        "weights": dict(r4_model.weights),
        "selection_counts": dict(r4_model.counts),
        "member_validation_brier": dict(r4_model.member_validation_brier),
        "selection_trace": list(r4_model.selection_trace),
        "member_engines": {
            "tabpfn4_raw_native": tab_engine + " (R1, raw 21 features, native NaN)",
            "tabpfn4_domain_imputed": tab_engine + " (R2, 26 engineered features, train median imputation)",
            "tabpfn4_domain_native": tab_engine + " (R3, 26 engineered features, native NaN)",
            "logistic_raw": "logistic_regression_baseline (R0, raw 21 features, train median imputation)",
            "lightgbm_domain_native": "lightgbm (26 engineered features, native NaN)",
            "logistic_domain_imputed": "logistic_regression (26 engineered features, train median imputation)",
        },
    }
    register_round(
        "R4",
        "Caruana Greedy Ensemble",
        "R4 Greedy Ens",
        "Caruana greedy forward ensemble selection (20 iterations with replacement on held-out "
        "validation predictions, minimizing validation Brier) over three validated TabPFN-4 variants "
        "(R1/R2/R3), LightGBM on engineered native-NaN features and logistic regression (raw and "
        "engineered); validation gate requires Brier down and PR-AUC up.",
        GreedyEnsembleSelection.engine_name,
        GreedyEnsembleSelection.display_name + (" · " + tab_display if mode == "offline-demo" else " · live"),
        "ensemble_of_validated_members",
        r4_val,
        r4_test,
        r4_model,
        X_val_eng_native,
        X_test_eng_native,
        r4_p_val,
        r4_p_test,
        extra={
            "ensemble_method": ensemble_details["method"],
            "selection_split": ensemble_details["selection_split"],
            "selection_metric": ensemble_details["selection_metric"],
            "n_iterations": ensemble_details["n_iterations"],
            "with_replacement": ensemble_details["with_replacement"],
            "candidate_members": ensemble_details["candidate_members"],
            "weights": ensemble_details["weights"],
            "selection_counts": ensemble_details["selection_counts"],
            "member_validation_brier": ensemble_details["member_validation_brier"],
            "selection_trace": ensemble_details["selection_trace"],
            "member_engines": ensemble_details["member_engines"],
        },
    )

    # Climatology reference baseline
    clim_val = compute_binary_metrics(y_val, np.full(len(y_val), train_rate), train_rate)
    clim_test = compute_binary_metrics(y_test, np.full(len(y_test), train_rate), train_rate)

    # Latest snapshot + decision rule for the briefing
    decision_threshold = select_decision_threshold(y_val, champion_ctx["p_val"])
    latest_pos = int(np.argmax(test_df["ts_utc"].to_numpy()))
    latest_prob = float(champion_ctx["p_test"][latest_pos])
    latest_ts = pd.Timestamp(test_df["ts_utc"].iloc[latest_pos]).isoformat()
    drivers = top_feature_drivers(champion_ctx["X_val"], y_val, k=5)
    latest_features = champion_ctx["X_test"].reset_index(drop=True).iloc[latest_pos]
    for driver in drivers:
        val = latest_features.get(driver["feature"], None)
        driver["latest_value"] = _sanitize(float(val)) if val is not None and not pd.isna(val) else None
    regime_label = (
        "ELEVATED VOL EXPANSION RISK" if latest_prob >= decision_threshold else "CALM / NO EXPANSION SIGNAL"
    )
    latest_signal = {
        "as_of_utc": latest_ts,
        "symbol": str(test_df["symbol"].iloc[latest_pos]),
        "champion_round": champion_id,
        "regime_probability": round(latest_prob, 6),
        "decision_threshold": decision_threshold,
        "regime_label": regime_label,
        "drivers": drivers,
        "source": DOOR15_REL,
    }

    champion_entry = next(item for item in rounds_report if item["round_id"] == champion_id)
    ablation = {
        "feature_set": "raw_21 + 5 domain features",
        "native_nan_round": "R3",
        "median_imputation_round": "R2",
        "native_nan": {"validation": r3_val, "test": r3_test},
        "median_imputation": {"validation": r2_val, "test": r2_test},
        "native_nan_validation_brier_delta": round(r3_val["brier"] - r2_val["brier"], 6),
        "native_nan_validation_pr_auc_delta": round(r3_val["pr_auc"] - r2_val["pr_auc"], 6),
        "native_nan_test_brier_delta": round(r3_test["brier"] - r2_test["brier"], 6),
        "native_nan_test_pr_auc_delta": round(r3_test["pr_auc"] - r2_test["pr_auc"], 6),
        "native_nan_wins_validation_brier": bool(r3_val["brier"] < r2_val["brier"]),
        "native_nan_wins_validation_pr_auc": bool(r3_val["pr_auc"] > r2_val["pr_auc"]),
    }

    door08_benchmark = run_door08_nan_benchmark(df08, ds08_ref, seed=SEED, mode=mode)

    meta = {
        "door": "door-03-impress-grandmaster",
        "track": 'Track B "In the Wild" — fail-closed autofit modelling loop',
        "execution_mode": mode,
        "live_tabpfn_used": bool(live_used),
        "seed": SEED,
        "engine_tabpfn": tab_engine,
        "engine_tabpfn_display": tab_display,
        "live_model_path": ma.LIVE_MODEL_PATH if mode == "live" else None,
        "live_client": "tabpfn-client>=0.11.2" if mode == "live" else None,
        "engine_baseline_logistic": "logistic_regression_baseline",
        "engine_ensemble": GreedyEnsembleSelection.engine_name,
        "ensemble_method": "caruana_greedy_forward_with_replacement",
        "ensemble_iterations": 20,
        "ensemble_selection_split": "validation",
        "primary_dataset": DOOR15_REL,
        "supporting_dataset": DOOR08_REL,
        "split_policy": "official chronological 70/15/15 (train/validation/test) from shared/datasets/MANIFEST.json",
        "split_counts": {
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "domain_features": list(DOMAIN_FEATURES),
        "domain_stats_fit_on": "train",
        "domain_stats": domain_stats,
        "surrogate_params": dict(getattr(tab_adapter, "params", {})) if mode == "offline-demo" else None,
        "calibration_reference": "train prevalence climatology for BSS; Brier Skill Score = 1 - Brier_model / Brier_climatology",
        "decision_rule": {
            "deployment_gate": GATE_RULE,
            "signal_threshold": "validation F1-maximising probability threshold on the champion round",
            "regime_label_rule": "p >= decision_threshold -> ELEVATED VOL EXPANSION RISK",
        },
        "disclaimer": (
            DRY_RUN_DISCLAIMER
            if mode == "offline-demo"
            else "Live TabPFN-4 research output on the official shared dataset split; not investment advice."
        ),
        "offline_demo_note": (
            "Offline-demo results use the deterministic sklearn surrogate labelled 'TabPFN-4 · offline demo', "
            "not the live TabPFN-4 API. Run --live with tabpfn / tabpfn-client to evaluate the real model."
            if mode == "offline-demo"
            else "Live TabPFN-4 results from the hosted tabpfn-client API (model_path='v4_default') on "
            "the official shared dataset split; not offline surrogate results."
        ),
        "output_files": output_files,
    }

    report: Dict[str, Any] = {
        "report_version": "1.0",
        "door": "door-03-impress-grandmaster",
        "meta": meta,
        "data_gate": gate_summary,
        "rounds": rounds_report,
        "champion_round": champion_id,
        "champion_label": "%s — %s" % (champion_entry["round_id"], champion_entry["name"]),
        "champion_test": champion_entry["test"],
        "champion_validation": champion_entry["validation"],
        "reference_baselines": {"climatology": {"validation": clim_val, "test": clim_test}},
        "ablation_native_nan_vs_imputation": ablation,
        "ensemble_selection": ensemble_details,
        "supporting_benchmarks": {"door08_nan_ablation": door08_benchmark},
        "latest_signal": latest_signal,
        "decision_rule": meta["decision_rule"],
    }
    metrics_payload = {
        "meta": meta,
        "data_gate": {
            "status": gate_summary["status"],
            "policy": gate_summary["policy"],
            "reference": gate_summary["reference"],
            "door15": gate_summary["door15"],
            "door08": {
                key: gate_summary["door08"][key]
                for key in (
                    "dataset_id",
                    "rows",
                    "features",
                    "contexts",
                    "split_counts",
                    "max_nan_drift",
                    "native_nan_contract_features",
                )
            },
        },
        "rounds": metrics_records,
        "champion_round": champion_id,
        "champion_label": report["champion_label"],
        "champion_validation": report["champion_validation"],
        "champion_test": report["champion_test"],
        "reference_baselines": report["reference_baselines"],
        "ablation_native_nan_vs_imputation": ablation,
        "ensemble_selection": ensemble_details,
        "supporting_benchmarks": {"door08_nan_ablation": door08_benchmark},
        "latest_signal": latest_signal,
        "decision_rule": meta["decision_rule"],
        "report_source": (
            "results/" + target_report_path.name
            if target_out == DEFAULT_OUT_DIR
            else target_report_path.name
        ),
    }

    write_json(target_report_path, report)
    write_json(target_metrics_path, metrics_payload)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Door 03 Track B autofit pipeline: fail-closed data gate + 5-round loop + OOS deployment gate."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--offline-demo", action="store_true", help="Deterministic offline demo (default).")
    mode_group.add_argument("--live", action="store_true", help="Use real TabPFN-4 (requires tabpfn/tabpfn_client).")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Directory for metrics/report JSON.")
    parser.add_argument("--door15", default=str(DEFAULT_DOOR15), help="Door 15 parquet path.")
    parser.add_argument("--door08", default=str(DEFAULT_DOOR08), help="Door 08 parquet path.")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="Dataset MANIFEST.json path.")
    parser.add_argument("--quiet", action="store_true", help="Suppress the run summary.")
    args = parser.parse_args(argv)
    mode = "live" if args.live else "offline-demo"
    try:
        report = run_pipeline(
            mode=mode,
            out_dir=Path(args.out_dir),
            door15_path=Path(args.door15),
            door08_path=Path(args.door08),
            manifest_path=Path(args.manifest),
        )
    except ma.LiveTabPFNUnavailable as exc:
        print("[autofit_pipeline] ERROR: %s" % exc, file=sys.stderr)
        return 2
    except DataGateError as exc:
        print("[autofit_pipeline] FAIL-CLOSED DATA GATE: %s" % exc, file=sys.stderr)
        return 3
    if not args.quiet:
        meta = report["meta"]
        gate = report["data_gate"]
        print(
            "[autofit_pipeline] mode=%s live_tabpfn_used=%s rows=%d splits=%s"
            % (
                meta["execution_mode"],
                meta["live_tabpfn_used"],
                gate["door15"]["rows"],
                meta["split_counts"],
            )
        )
        print(
            "[autofit_pipeline] data gate: PASSED (door15 schema/NaN drift/PIT + door08 native-NaN contract)"
        )
        for rnd in report["rounds"]:
            gate_info = rnd["gate"]
            outcome = "CHAMPION" if gate_info["passed"] else "GATE FAILED -> keep %s" % gate_info["champion_after"]
            if gate_info.get("seed_champion"):
                outcome = "seed champion"
            print(
                "[autofit_pipeline] %s %-26s val Brier=%.4f val PR-AUC=%.4f val BSS=%+.4f | test BSS=%+.4f | gate=%s"
                % (
                    rnd["round_id"],
                    rnd["name"],
                    rnd["validation"]["brier"],
                    rnd["validation"]["pr_auc"],
                    rnd["validation"]["brier_skill_score"],
                    rnd["test"]["brier_skill_score"],
                    outcome,
                )
            )
        ct = report["champion_test"]
        print(
            "[autofit_pipeline] champion %s | test ROC-AUC=%.4f PR-AUC=%.4f Brier=%.4f BSS=%+.4f LogLoss=%.4f ECE=%.4f"
            % (
                report["champion_label"],
                ct["roc_auc"],
                ct["pr_auc"],
                ct["brier"],
                ct["brier_skill_score"],
                ct["log_loss"],
                ct["ece"],
            )
        )
        out_files = report["meta"].get("output_files", {})
        print(
            "[autofit_pipeline] wrote %s/%s and %s/%s"
            % (
                args.out_dir,
                out_files.get("metrics", "metrics.json"),
                args.out_dir,
                out_files.get("report", "autofit_session_report.json"),
            )
        )
        if out_files.get("live_metrics_preserved"):
            print(
                "[autofit_pipeline] live metrics.json preserved; offline-demo check written to %s/metrics_offline_demo.json"
                % args.out_dir
            )
        if mode == "offline-demo":
            print("[autofit_pipeline] Note: offline-demo uses the sklearn surrogate 'TabPFN-4 · offline demo' (not live API results).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
