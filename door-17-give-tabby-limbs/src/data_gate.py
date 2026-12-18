#!/usr/bin/env python3
"""Fail-closed data gate for Door 17 quadruped sensor logs.

Validates the episode-level split contract, schema, sensor features, torque
targets, binary fall-warning target and leakage isolation. Any violation raises
``DataGateError`` and the CLI exits with code 2.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

DOOR_DIR = Path(__file__).resolve().parents[1]
DEFAULT_LOG_PATH = DOOR_DIR / "data" / "quadruped_sensor_logs.parquet"

SPLITS: Tuple[str, ...] = ("train", "validation", "test")
ALL_SCENARIOS: Tuple[str, ...] = (
    "dry_floor",
    "icy_floor_parcel",
    "icy_gust_perturbation",
)
ICE_SCENARIOS: Tuple[str, ...] = ("icy_floor_parcel", "icy_gust_perturbation")
EPISODE_ROLES: Tuple[str, ...] = ("dry_train", "adaptation", "validation", "test")
FORBIDDEN_FEATURE_TOKENS: Tuple[str, ...] = (
    "target",
    "label",
    "future",
    "forward",
    "leak",
    "lookahead",
    "fall",
    "z_future",
)


class DataGateError(RuntimeError):
    """Raised when the fail-closed data gate rejects the log file."""

    def __init__(self, reasons: Sequence[str]) -> None:
        self.reasons = list(dict.fromkeys(reasons))
        super().__init__(
            "Fail-closed data gate rejected input (%d issue(s)): %s"
            % (len(self.reasons), "; ".join(self.reasons))
        )


@dataclass(frozen=True)
class DatasetSchema:
    features: Tuple[str, ...]
    tau_columns: Tuple[str, ...]
    meta_columns: Tuple[str, ...]
    target: str = "fall_within_10_steps"
    split_column: str = "split"
    episode_column: str = "episode_id"
    step_column: str = "step"
    scenario_column: str = "scenario"
    role_column: str = "episode_role"
    seed_column: str = "seed"
    forbidden_feature_tokens: Tuple[str, ...] = FORBIDDEN_FEATURE_TOKENS
    expected_splits: Tuple[str, ...] = SPLITS
    expected_scenarios: Tuple[str, ...] = ALL_SCENARIOS
    ice_scenarios: Tuple[str, ...] = ICE_SCENARIOS
    expected_roles: Tuple[str, ...] = EPISODE_ROLES

    @property
    def expected_columns(self) -> Tuple[str, ...]:
        columns = (
            list(self.meta_columns)
            + list(self.features)
            + list(self.tau_columns)
            + [self.target]
        )
        return tuple(dict.fromkeys(columns))


def default_schema() -> DatasetSchema:
    # Import lazily so the gate stays importable without heavy simulation deps.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from sim_env import FEATURE_NAMES, META_COLUMNS, TARGET_COLUMN, TAU_COLUMNS
    except Exception:  # pragma: no cover - direct module loading fallback
        from .sim_env import FEATURE_NAMES, META_COLUMNS, TARGET_COLUMN, TAU_COLUMNS  # type: ignore

    return DatasetSchema(
        features=tuple(FEATURE_NAMES),
        tau_columns=tuple(TAU_COLUMNS),
        meta_columns=tuple(META_COLUMNS),
        target=TARGET_COLUMN,
    )


def _validate_schema(df: pd.DataFrame, schema: DatasetSchema) -> List[str]:
    reasons: List[str] = []
    if not isinstance(df, pd.DataFrame):
        return ["input is not a pandas DataFrame"]
    if df.empty:
        return ["dataset is empty"]
    if df.columns.duplicated().any():
        reasons.append("dataset contains duplicate column names")
    missing = sorted(set(schema.expected_columns) - set(df.columns))
    extra = sorted(set(df.columns) - set(schema.expected_columns))
    if missing:
        reasons.append("schema missing columns: %s" % ", ".join(missing))
    if extra:
        reasons.append("schema unexpected columns: %s" % ", ".join(extra))
    overlap = sorted(
        (set(schema.features) & set(schema.tau_columns))
        | (set(schema.features) & set(schema.meta_columns))
        | (set(schema.tau_columns) & set(schema.meta_columns))
        | ({schema.target} & (set(schema.features) | set(schema.tau_columns)))
    )
    if overlap:
        reasons.append("column contract overlap: %s" % ", ".join(overlap))
    for feature in schema.features:
        if feature in df.columns:
            if not pd.api.types.is_numeric_dtype(df[feature]):
                reasons.append("non-numeric feature column: %s" % feature)
            elif df[feature].isna().any():
                reasons.append("feature column contains NaN: %s" % feature)
            elif not np.isfinite(df[feature].to_numpy(dtype=float)).all():
                reasons.append("feature column contains non-finite values: %s" % feature)
    for col in schema.tau_columns:
        if col not in df.columns:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            reasons.append("non-numeric torque target column: %s" % col)
            continue
        values = df[col].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            reasons.append("torque target column contains NaN/non-finite: %s" % col)
        elif float(values.min()) < -1.000001 or float(values.max()) > 1.000001:
            reasons.append("torque target column outside [-1, 1]: %s" % col)
    if schema.target in df.columns:
        target = pd.to_numeric(df[schema.target], errors="coerce")
        if target.isna().any():
            reasons.append("target contract violated: NaN or non-numeric target values")
        else:
            values = set(target.unique().tolist())
            if not values.issubset({0, 1}):
                reasons.append("target contract violated: target must be binary {0, 1}")
            elif len(values) < 2:
                reasons.append("target contract violated: both classes {0, 1} required")
    for col in (schema.episode_column, schema.split_column, schema.scenario_column, schema.role_column):
        if col in df.columns and (df[col].isna().any() or (df[col].astype(str).str.len() == 0).any()):
            reasons.append("meta column contains NaN/empty values: %s" % col)
    if schema.seed_column in df.columns:
        seeds = pd.to_numeric(df[schema.seed_column], errors="coerce")
        if seeds.isna().any() or not np.allclose(seeds, np.round(seeds)):
            reasons.append("seed column must contain integers")
    if schema.step_column in df.columns:
        steps = pd.to_numeric(df[schema.step_column], errors="coerce")
        if steps.isna().any() or not np.allclose(steps, np.round(steps)):
            reasons.append("step column must contain integers")
    return reasons


def split_episode_ids(df: pd.DataFrame, schema: Optional[DatasetSchema] = None) -> Dict[str, List[str]]:
    """Return sorted episode ids per split (raises on overlapping episodes)."""
    sc = schema or default_schema()
    mapping: Dict[str, set] = {}
    for episode_id, split in zip(
        df[sc.episode_column].astype(str), df[sc.split_column].astype(str)
    ):
        mapping.setdefault(episode_id, set()).add(split)
    overlaps = {ep: sorted(s) for ep, s in mapping.items() if len(s) > 1}
    if overlaps:
        raise DataGateError(
            ["episode split overlap: %s" % "; ".join("%s=%s" % (k, v) for k, v in sorted(overlaps.items()))]
        )
    result: Dict[str, List[str]] = {name: [] for name in sc.expected_splits}
    for ep, splits in sorted(mapping.items()):
        split_name = next(iter(splits))
        result.setdefault(split_name, []).append(ep)
    return result


def _validate_episode_contract(df: pd.DataFrame, schema: DatasetSchema) -> List[str]:
    reasons: List[str] = []
    if df.empty:
        return reasons
    for col in (
        schema.episode_column,
        schema.split_column,
        schema.scenario_column,
        schema.role_column,
    ):
        if col not in df.columns:
            return reasons
    observed_splits = set(df[schema.split_column].astype(str).unique().tolist())
    if observed_splits != set(schema.expected_splits):
        reasons.append(
            "split contract violated: expected %s, got %s"
            % (list(schema.expected_splits), sorted(observed_splits))
        )
        return reasons
    observed_scenarios = set(df[schema.scenario_column].astype(str).unique().tolist())
    unknown = sorted(observed_scenarios - set(schema.expected_scenarios))
    if unknown:
        reasons.append("unknown scenarios: %s" % ", ".join(unknown))
    observed_roles = set(df[schema.role_column].astype(str).unique().tolist())
    unknown_roles = sorted(observed_roles - set(schema.expected_roles))
    if unknown_roles:
        reasons.append("unknown episode roles: %s" % ", ".join(unknown_roles))

    # Episode-level metadata must be unique and leak-free.
    for episode_id, block in df.groupby(schema.episode_column, sort=True):
        splits = set(block[schema.split_column].astype(str))
        scenarios = set(block[schema.scenario_column].astype(str))
        roles = set(block[schema.role_column].astype(str))
        seeds = set(block[schema.seed_column].astype(int))
        if len(splits) != 1:
            reasons.append("episode split overlap: %s in %s" % (episode_id, sorted(splits)))
        if len(scenarios) != 1:
            reasons.append("episode %s spans multiple scenarios" % episode_id)
        if len(roles) != 1:
            reasons.append("episode %s spans multiple episode roles" % episode_id)
        if len(seeds) != 1:
            reasons.append("episode %s spans multiple seeds" % episode_id)
        steps = block[schema.step_column].to_numpy(dtype=int)
        if not np.array_equal(np.sort(steps), np.arange(len(block))):
            reasons.append("episode %s steps are not contiguous 0..n-1" % episode_id)
        split_name = next(iter(splits))
        scenario = next(iter(scenarios))
        role = next(iter(roles))
        if split_name in ("validation", "test"):
            if scenario not in schema.ice_scenarios:
                reasons.append("%s episode %s must be on an icy scenario" % (split_name, episode_id))
            if role != split_name:
                reasons.append("episode role %r mismatches split %r for %s" % (role, split_name, episode_id))
        elif split_name == "train":
            if role == "dry_train" and scenario != "dry_floor":
                reasons.append("dry_train episode %s must be dry_floor" % episode_id)
            if role == "adaptation" and scenario not in schema.ice_scenarios:
                reasons.append("adaptation episode %s must be an icy scenario" % episode_id)
            if role not in ("dry_train", "adaptation"):
                reasons.append("train episode %s has invalid role %r" % (episode_id, role))

    # Split overlap guard (same episode_id cannot appear under two splits).
    try:
        split_episode_ids(df, schema)
    except DataGateError as exc:
        reasons.extend(exc.reasons)

    # Scenario coverage: validation and test must cover both icy scenarios.
    for split_name in ("validation", "test"):
        block_scenarios = set(
            df.loc[df[schema.split_column].astype(str) == split_name, schema.scenario_column]
            .astype(str)
            .unique()
            .tolist()
        )
        missing = sorted(set(schema.ice_scenarios) - block_scenarios)
        if missing:
            reasons.append("%s split missing icy scenarios: %s" % (split_name, ", ".join(missing)))
    train_scenarios = set(
        df.loc[df[schema.split_column].astype(str) == "train", schema.scenario_column]
        .astype(str)
        .unique()
        .tolist()
    )
    if "dry_floor" not in train_scenarios:
        reasons.append("train split missing dry_floor rows")

    # Warning target must have both classes in validation and test (and overall).
    for split_name in ("validation", "test"):
        sub = df.loc[df[schema.split_column].astype(str) == split_name, schema.target]
        values = set(pd.to_numeric(sub, errors="coerce").dropna().unique().tolist())
        if not {0, 1}.issubset(values):
            reasons.append("warning target missing a class in %s split" % split_name)
    return reasons


def check_leakage(df: pd.DataFrame, schema: DatasetSchema) -> List[str]:
    reasons: List[str] = []
    for feature in schema.features:
        lowered = str(feature).lower()
        for token in schema.forbidden_feature_tokens:
            if str(token).lower() in lowered:
                reasons.append(
                    "leakage guard: forbidden feature name %r contains %r" % (feature, token)
                )
    if "z_future_5" in df.columns or "z_future_5" in schema.features:
        reasons.append("leakage guard: future height z_future_5 is forbidden in the clean contract")
    return reasons


def validate_episode_logs(
    df: pd.DataFrame, schema: Optional[DatasetSchema] = None
) -> Dict[str, Any]:
    """Validate the full Door 17 contract; raise ``DataGateError`` on failure."""
    sc = schema or default_schema()
    reasons = _validate_schema(df, sc)
    if not reasons:
        reasons.extend(check_leakage(df, sc))
        reasons.extend(_validate_episode_contract(df, sc))
    if reasons:
        raise DataGateError(reasons)
    split_eps = split_episode_ids(df, sc)
    rows_by_split = {
        split_name: int((df[sc.split_column].astype(str) == split_name).sum())
        for split_name in sc.expected_splits
    }
    scenarios_by_split = {
        split_name: sorted(
            df.loc[df[sc.split_column].astype(str) == split_name, sc.scenario_column]
            .astype(str)
            .unique()
            .tolist()
        )
        for split_name in sc.expected_splits
    }
    positives = {
        split_name: int(
            pd.to_numeric(
                df.loc[df[sc.split_column].astype(str) == split_name, sc.target]
            ).sum()
        )
        for split_name in sc.expected_splits
    }
    return {
        "status": "passed",
        "policy": "fail_closed",
        "door": 17,
        "rows": int(len(df)),
        "feature_count": len(sc.features),
        "torque_target_count": len(sc.tau_columns),
        "target": sc.target,
        "split_counts": rows_by_split,
        "episode_counts": {k: len(v) for k, v in split_eps.items()},
        "episode_ids_by_split": split_eps,
        "scenarios_by_split": scenarios_by_split,
        "positive_counts_by_split": positives,
        "positive_rate_by_split": {
            k: (float(positives[k]) / rows_by_split[k] if rows_by_split[k] else 0.0)
            for k in sc.expected_splits
        },
        "checks": [
            "schema_exact_columns",
            "numeric_finite_features",
            "torque_targets_bounded",
            "binary_fall_warning_target",
            "episode_split_disjoint",
            "episode_steps_contiguous",
            "validation_test_icy_only",
            "train_dry_plus_adaptation",
            "leakage_feature_isolation",
        ],
    }


def validate_log_file(
    path: Optional[Path] = None, schema: Optional[DatasetSchema] = None
) -> Dict[str, Any]:
    log_path = Path(path) if path is not None else DEFAULT_LOG_PATH
    if not log_path.is_file():
        raise DataGateError(["log file missing: %s" % log_path.name])
    df = pd.read_parquet(log_path)
    summary = validate_episode_logs(df, schema)
    summary["path"] = log_path.name
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Fail-closed data gate for Door 17 sensor logs.")
    parser.add_argument(
        "--validate",
        nargs="?",
        const=str(DEFAULT_LOG_PATH),
        default=str(DEFAULT_LOG_PATH),
        help="Validate a sensor log parquet (default: data/quadruped_sensor_logs.parquet).",
    )
    args = parser.parse_args(argv)
    try:
        summary = validate_log_file(Path(args.validate))
    except DataGateError as exc:
        print("[door17 data_gate] FAIL: %s" % exc, file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
