#!/usr/bin/env python3
"""Fail-closed data gate for Door 03 (schema, NaN drift, PIT and native-NaN contracts).

Extracted from ``autofit_pipeline.py``; the main script re-exports every symbol
for backward compatibility.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DOOR15_REL = "shared/datasets/door15_rel_vol_regime.parquet"
DOOR08_REL = "shared/datasets/door08_tabpfn4_thinking.parquet"
MANIFEST_REL = "shared/datasets/MANIFEST.json"
DEFAULT_MANIFEST = REPO_ROOT / MANIFEST_REL
NAN_DRIFT_TOLERANCE = 0.015
PIT_AS_OF = pd.Timestamp("2026-09-18 16:00:00+00:00")
SPLITS = ("train", "validation", "test")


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


__all__ = [
    "REPO_ROOT",
    "DOOR15_REL",
    "DOOR08_REL",
    "MANIFEST_REL",
    "DEFAULT_MANIFEST",
    "SPLITS",
    "NAN_DRIFT_TOLERANCE",
    "PIT_AS_OF",
    "DataGateError",
    "load_reference",
    "_nan_drift",
    "_check_door15",
    "_check_door08",
    "run_data_gate",
]
