#!/usr/bin/env python3
"""Reusable fail-closed data gate for an upcoming Door submission.

The gate is task-agnostic until the official brief lands. It validates an
explicit ``DatasetSchema`` (columns, dtypes, binary target, official splits,
chronological order, feature/target leakage isolation) and lists local KC
datasets from ``shared/datasets/MANIFEST.json``. It never invents a target,
dataset, split, or task detail.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

DOOR_NUMBER = 22
DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent
MANIFEST_REL = "shared/datasets/MANIFEST.json"
DEFAULT_MANIFEST = REPO_ROOT / MANIFEST_REL
SPLITS: Tuple[str, ...] = ("train", "validation", "test")
NAN_DRIFT_TOLERANCE = 0.015
FORBIDDEN_FEATURE_TOKENS: Tuple[str, ...] = (
    "target",
    "label",
    "future",
    "forward",
    "leak",
    "lookahead",
)


class DataGateError(RuntimeError):
    """Raised when the fail-closed data gate rejects any contract."""

    def __init__(self, reasons: Sequence[str]) -> None:
        self.reasons = list(reasons)
        super().__init__(
            "Fail-closed data gate rejected input (%d issue(s)): %s"
            % (len(self.reasons), "; ".join(self.reasons))
        )


@dataclass(frozen=True)
class DatasetSchema:
    """Explicit contract supplied by the opening-day brief / manifest."""

    features: Tuple[str, ...]
    meta_columns: Tuple[str, ...] = ()
    target: str = "target"
    split: str = "split"
    time_column: Optional[str] = None
    order_column: Optional[str] = None
    group_column: Optional[str] = None
    row_id_column: Optional[str] = None
    expected_splits: Tuple[str, ...] = SPLITS
    forbidden_feature_tokens: Tuple[str, ...] = FORBIDDEN_FEATURE_TOKENS

    @property
    def expected_columns(self) -> Tuple[str, ...]:
        columns = list(self.meta_columns) + list(self.features) + [self.target, self.split]
        for optional in (self.time_column, self.order_column, self.group_column, self.row_id_column):
            if optional and optional not in columns:
                columns.append(optional)
        return tuple(columns)


def load_manifest(path: Optional[Path] = None) -> Dict[str, Any]:
    manifest_path = Path(path) if path is not None else DEFAULT_MANIFEST
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise DataGateError(["manifest unreadable: %s" % manifest_path.name]) from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("datasets"), list):
        raise DataGateError(["manifest missing datasets list"])
    return payload


def _find_entry(dataset_id: str, manifest_path: Optional[Path] = None) -> Dict[str, Any]:
    payload = load_manifest(manifest_path)
    for entry in payload["datasets"]:
        if isinstance(entry, dict) and str(entry.get("id")) == dataset_id:
            return entry
    raise DataGateError(["dataset %r not found in manifest" % dataset_id])


def candidate_datasets(
    manifest_path: Optional[Path] = None,
    datasets_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Return manifest datasets whose local parquet exists (no task assumptions)."""
    manifest_file = Path(manifest_path) if manifest_path is not None else DEFAULT_MANIFEST
    payload = load_manifest(manifest_file)
    base = Path(datasets_dir) if datasets_dir is not None else manifest_file.resolve().parent
    candidates: List[Dict[str, Any]] = []
    for entry in payload["datasets"]:
        if not isinstance(entry, dict):
            continue
        file_name = entry.get("file")
        if not file_name:
            continue
        parquet_path = base / str(file_name)
        if not parquet_path.is_file():
            continue
        target = entry.get("target") if isinstance(entry.get("target"), dict) else {}
        split = entry.get("split") if isinstance(entry.get("split"), dict) else {}
        candidates.append(
            {
                "id": entry.get("id"),
                "door": entry.get("door"),
                "file": file_name,
                "relative_path": "shared/datasets/%s" % file_name
                if base.resolve() == (REPO_ROOT / "shared" / "datasets").resolve()
                else str(file_name),
                "title": entry.get("title"),
                "mode": entry.get("mode"),
                "rows": int(entry.get("rows") or 0),
                "feature_count": int(entry.get("feature_count") or len(entry.get("features", []))),
                "target_name": target.get("name", "target"),
                "target_type": target.get("type"),
                "positive_rate": target.get("positive_rate"),
                "split_policy": split.get("policy"),
                "split_counts": split.get("counts"),
            }
        )
    return sorted(candidates, key=lambda item: str(item.get("id")))


def contract_from_manifest(
    dataset_id: str,
    manifest_path: Optional[Path] = None,
) -> DatasetSchema:
    """Build a DatasetSchema from an existing manifest entry."""
    entry = _find_entry(dataset_id, manifest_path)
    features = tuple(str(f) for f in entry.get("features", []))
    meta = tuple(str(c) for c in entry.get("meta_columns", []))
    target = str((entry.get("target") or {}).get("name", "target"))
    time_column = entry.get("time_column") or ("ts_utc" if "ts_utc" in meta else None)
    order_column = entry.get("order_column") or ("row_order" if "row_order" in meta else None)
    group_column = entry.get("group_column") or ("context" if "context" in meta else None)
    row_id_column = entry.get("row_id_column") or (
        "row_id" if "row_id" in meta else ("id" if "id" in meta else None)
    )
    return DatasetSchema(
        features=features,
        meta_columns=meta,
        target=target,
        split="split",
        time_column=str(time_column) if time_column else None,
        order_column=str(order_column) if order_column else None,
        group_column=str(group_column) if group_column else None,
        row_id_column=str(row_id_column) if row_id_column else None,
    )


def _validate_schema(df: Any, schema: DatasetSchema) -> List[str]:
    reasons: List[str] = []
    if not isinstance(df, pd.DataFrame):
        return ["input is not a pandas DataFrame"]
    if df.empty:
        return ["dataset is empty"]
    if len(set(schema.features)) != len(schema.features):
        reasons.append("feature list contains duplicate names")
    if any(not str(feature).strip() for feature in schema.features):
        reasons.append("feature list contains an empty name")
    overlap = sorted(
        set(schema.features) & (set(schema.meta_columns) | {schema.target, schema.split})
    )
    if overlap:
        reasons.append("feature/target/meta overlap: %s" % ", ".join(overlap))
    if df.columns.duplicated().any():
        reasons.append("dataset contains duplicate column names")
    expected = set(schema.expected_columns)
    missing = sorted(expected - set(df.columns))
    extra = sorted(set(df.columns) - expected)
    if missing:
        reasons.append("schema missing columns: %s" % ", ".join(map(str, missing)))
    if extra:
        reasons.append("schema unexpected columns: %s" % ", ".join(map(str, extra)))
    for feature in schema.features:
        if feature in df.columns and not pd.api.types.is_numeric_dtype(df[feature]):
            reasons.append("non-numeric feature column: %s" % feature)
    if schema.target in df.columns:
        target = pd.to_numeric(df[schema.target], errors="coerce")
        if target.isna().any():
            reasons.append("target contract violated: NaN or non-numeric target values")
        else:
            values = set(target.unique().tolist())
            if not values.issubset({0, 1}):
                reasons.append("target contract violated: target must be binary {0, 1}")
            elif len(values) < 2:
                reasons.append("target contract violated: both classes {0, 1} are required")
    if schema.split in df.columns:
        split_series = df[schema.split]
        if split_series.isna().any():
            reasons.append("split contract violated: NaN split labels")
        else:
            labels = set(split_series.astype(str).unique().tolist())
            expected_splits = set(schema.expected_splits)
            if labels != expected_splits:
                reasons.append(
                    "split contract violated: expected %s, got %s"
                    % (list(schema.expected_splits), sorted(labels))
                )
            else:
                for split_name in schema.expected_splits:
                    if int((split_series.astype(str) == split_name).sum()) == 0:
                        reasons.append("split contract violated: empty split %s" % split_name)
    return reasons


def _split_boundaries(
    subset: pd.DataFrame,
    schema: DatasetSchema,
    values: pd.Series,
    label: str,
) -> List[str]:
    reasons: List[str] = []
    splits = list(schema.expected_splits)
    for split_name in splits:
        block = values[subset[schema.split].astype(str) == split_name]
        if block.empty:
            reasons.append("chronological split violation: empty %s block (%s)" % (split_name, label))
    for left, right in zip(splits, splits[1:]):
        left_block = values[subset[schema.split].astype(str) == left]
        right_block = values[subset[schema.split].astype(str) == right]
        if len(left_block) and len(right_block) and not bool(left_block.max() < right_block.min()):
            reasons.append(
                "chronological split violation: %s block max is not before %s block min (%s)"
                % (left, right, label)
            )
    return reasons


def _check_split_chronology(df: pd.DataFrame, schema: DatasetSchema) -> List[str]:
    if schema.split not in df.columns:
        return []
    expected = set(schema.expected_splits)
    observed = set(df[schema.split].dropna().astype(str).unique().tolist())
    if observed != expected or df[schema.split].isna().any():
        return []
    if schema.order_column and schema.order_column in df.columns:
        order = pd.to_numeric(df[schema.order_column], errors="coerce")
        if order.isna().any():
            return ["chronological split violation: order column has NaN/non-numeric values"]
        if schema.group_column and schema.group_column in df.columns:
            if df[schema.group_column].isna().any():
                return ["chronological split violation: group column has NaN values"]
            reasons: List[str] = []
            groups = sorted(df[schema.group_column].astype(str).unique().tolist())
            for group in groups:
                sub = df[df[schema.group_column].astype(str) == group]
                sub_order = pd.to_numeric(sub[schema.order_column], errors="coerce")
                if sub_order.isna().any() or not np.allclose(
                    np.sort(sub_order.to_numpy(dtype=float)), np.arange(len(sub))
                ):
                    reasons.append(
                        "chronological split violation: order column is not contiguous 0..n-1 for group %s"
                        % group
                    )
                    continue
                reasons.extend(_split_boundaries(sub, schema, sub_order, "group %s" % group))
            return reasons
        if not np.allclose(np.sort(order.to_numpy(dtype=float)), np.arange(len(df))):
            return ["chronological split violation: order column is not contiguous 0..n-1"]
        return _split_boundaries(df, schema, order, "dataset")
    if schema.time_column and schema.time_column in df.columns:
        timestamps = df[schema.time_column]
        if not pd.api.types.is_datetime64_any_dtype(timestamps):
            return ["chronological split violation: time column %s is not datetime64" % schema.time_column]
        if timestamps.isna().any():
            return ["chronological split violation: time column contains NaT"]
        reasons = []
        for split_name in schema.expected_splits:
            block = timestamps[df[schema.split].astype(str) == split_name]
            if not block.empty and not bool(block.is_monotonic_increasing):
                reasons.append(
                    "chronological split violation: %s timestamps are not monotonic increasing"
                    % split_name
                )
        reasons.extend(_split_boundaries(df, schema, timestamps, "timestamp"))
        return reasons
    split_order = {name: index for index, name in enumerate(schema.expected_splits)}
    codes = df[schema.split].astype(str).map(split_order)
    if codes.isna().any() or bool((codes.diff().fillna(0) < 0).any()):
        return [
            "chronological split violation: rows are not stored as contiguous %s blocks"
            % " -> ".join(schema.expected_splits)
        ]
    return []


def check_schema(df: Any, schema: DatasetSchema) -> List[str]:
    """Return schema contract violations (empty list means pass)."""
    return _validate_schema(df, schema)


def check_leakage(df: Any, schema: DatasetSchema) -> List[str]:
    """Return leakage/chronology violations (empty list means pass)."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        return []
    reasons: List[str] = []
    for feature in schema.features:
        lowered = str(feature).lower()
        if any(str(tok).lower() in lowered for tok in schema.forbidden_feature_tokens):
            reasons.append(
                "leakage guard: forbidden feature name %r (target/future token)" % feature
            )
    if schema.row_id_column and schema.row_id_column in df.columns:
        ids = df[schema.row_id_column]
        if ids.isna().any():
            reasons.append("leakage guard: row id column contains NaN")
        elif ids.duplicated().any():
            reasons.append("leakage guard: row id column contains duplicate values")
    reasons.extend(_check_split_chronology(df, schema))
    return reasons


def _summary(df: pd.DataFrame, schema: DatasetSchema) -> Dict[str, Any]:
    counts = {
        split_name: int((df[schema.split].astype(str) == split_name).sum())
        for split_name in schema.expected_splits
    }
    return {
        "status": "passed",
        "policy": "fail_closed",
        "door": DOOR_NUMBER,
        "rows": int(len(df)),
        "feature_count": len(schema.features),
        "split_counts": counts,
        "checks": [
            "schema_exact_columns",
            "numeric_features",
            "binary_target",
            "official_splits",
            "chronological_split",
            "leakage_feature_isolation",
        ],
    }


def run_data_gate(df: Any, schema: DatasetSchema) -> Dict[str, Any]:
    """Validate schema + split chronology + leakage; raise DataGateError on failure."""
    reasons = _validate_schema(df, schema) + check_leakage(df, schema)
    if reasons:
        seen: List[str] = []
        for reason in reasons:
            if reason not in seen:
                seen.append(reason)
        raise DataGateError(seen)
    return _summary(df, schema)


def validate_manifest_dataset(
    dataset_id: str,
    manifest_path: Optional[Path] = None,
    check_nan_drift: bool = True,
    check_manifest_counts: bool = True,
) -> Dict[str, Any]:
    """Load a manifest dataset from shared/datasets and apply all contracts."""
    manifest_file = Path(manifest_path) if manifest_path is not None else DEFAULT_MANIFEST
    entry = _find_entry(dataset_id, manifest_file)
    file_name = str(entry.get("file") or "")
    parquet_path = manifest_file.resolve().parent / file_name
    if not file_name or not parquet_path.is_file():
        raise DataGateError(["dataset file missing for %r" % dataset_id])
    df = pd.read_parquet(parquet_path)
    schema = contract_from_manifest(dataset_id, manifest_file)
    reasons = _validate_schema(df, schema) + check_leakage(df, schema)
    if check_manifest_counts:
        expected_rows = entry.get("rows")
        if expected_rows is not None and int(expected_rows) != int(len(df)):
            reasons.append(
                "manifest row count mismatch: expected %d, got %d" % (int(expected_rows), len(df))
            )
        expected_features = entry.get("feature_count")
        if expected_features is not None and int(expected_features) != len(schema.features):
            reasons.append(
                "manifest feature count mismatch: expected %d, got %d"
                % (int(expected_features), len(schema.features))
            )
        expected_counts = (entry.get("split") or {}).get("counts", {})
        if isinstance(expected_counts, dict):
            for split_name in schema.expected_splits:
                if split_name in expected_counts and schema.split in df.columns:
                    actual = int((df[schema.split].astype(str) == split_name).sum())
                    if actual != int(expected_counts[split_name]):
                        reasons.append(
                            "manifest split count mismatch for %s: expected %d, got %d"
                            % (split_name, int(expected_counts[split_name]), actual)
                        )
    if check_nan_drift:
        reference = entry.get("missing_fraction_by_feature", {}) or {}
        for feature in schema.features:
            if feature in df.columns and feature in reference:
                actual = float(df[feature].isna().mean())
                expected = float(reference[feature])
                if abs(actual - expected) > NAN_DRIFT_TOLERANCE:
                    reasons.append(
                        "NaN drift for %s: actual %.4f vs manifest %.4f (tolerance %.3f)"
                        % (feature, actual, expected, NAN_DRIFT_TOLERANCE)
                    )
    if reasons:
        raise DataGateError(list(dict.fromkeys(reasons)))
    summary = _summary(df, schema)
    summary.update(
        {
            "dataset_id": dataset_id,
            "path": "shared/datasets/%s" % file_name,
            "manifest_contract": True,
        }
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Reusable fail-closed data gate for upcoming doors.")
    parser.add_argument("--manifest", default=None, help="Path to shared/datasets/MANIFEST.json.")
    parser.add_argument(
        "--list-candidates",
        action="store_true",
        help="List manifest datasets with local parquet present.",
    )
    parser.add_argument("--validate", default=None, help="Validate one manifest dataset id.")
    args = parser.parse_args(argv)
    manifest_path = Path(args.manifest) if args.manifest else None
    try:
        if args.validate:
            payload: Any = validate_manifest_dataset(args.validate, manifest_path)
        else:
            payload = candidate_datasets(manifest_path)
    except DataGateError as exc:
        print("[data_gate] FAIL: %s" % exc, file=sys.stderr)
        return 2
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
