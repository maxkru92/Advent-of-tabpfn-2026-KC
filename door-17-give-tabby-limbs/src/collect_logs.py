#!/usr/bin/env python3
"""Generate episodic Door 17 sensor logs with the expert PD/gait controller.

Output: ``data/quadruped_sensor_logs.parquet``.

Splits are strictly separated by ``episode_id``:
  * train: dry_floor episodes + a few icy adaptation episodes
  * validation: icy_floor_parcel + icy_gust_perturbation
  * test: icy_floor_parcel + icy_gust_perturbation (held out)

Columns: episode metadata, 30 sensor features, 8 expert torque targets
``tau_0..tau_7`` (one predict call, multi-output), and the binary warning
target ``fall_within_10_steps`` (0.5 s look-ahead at 20 Hz).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
DOOR_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_gate import DEFAULT_LOG_PATH, validate_episode_logs  # noqa: E402
from sim_env import (  # noqa: E402
    DEFAULT_MAX_STEPS,
    EPISODE_PLAN,
    FEATURE_NAMES,
    META_COLUMNS,
    TARGET_COLUMN,
    TAU_COLUMNS,
    rollout_expert_episode,
)


def build_log_frame(
    max_steps: int = DEFAULT_MAX_STEPS,
    backend: str = "auto",
) -> pd.DataFrame:
    """Roll every planned episode and return the full DataFrame."""
    records: List[Dict[str, Any]] = []
    for block in EPISODE_PLAN:
        for seed in block["seeds"]:
            rollout = rollout_expert_episode(
                block["scenario"], int(seed), max_steps=max_steps, backend=backend
            )
            episode_id = "%s_%d" % (block["prefix"], int(seed))
            n = rollout["steps"]
            features = rollout["features"]
            actions = rollout["actions"]
            labels = rollout["labels"]
            for step in range(n):
                row: Dict[str, Any] = {
                    "episode_id": episode_id,
                    "step": int(step),
                    "split": block["split"],
                    "scenario": block["scenario"],
                    "seed": int(seed),
                    "episode_role": block["episode_role"],
                    "backend": rollout["backend"],
                }
                for idx, name in enumerate(FEATURE_NAMES):
                    row[name] = float(features[step, idx])
                for idx, name in enumerate(TAU_COLUMNS):
                    row[name] = float(actions[step, idx])
                row[TARGET_COLUMN] = int(labels[step])
                records.append(row)
    df = pd.DataFrame.from_records(records)
    ordered = (
        list(META_COLUMNS)
        + list(FEATURE_NAMES)
        + list(TAU_COLUMNS)
        + [TARGET_COLUMN]
    )
    return df[ordered]


def write_logs(df: pd.DataFrame, out_path: Path) -> Path:
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(target)
    return target


def summarize_frame(df: pd.DataFrame) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "rows": int(len(df)),
        "features": len(FEATURE_NAMES),
        "torque_targets": len(TAU_COLUMNS),
        "backend": sorted(df["backend"].astype(str).unique().tolist()),
        "splits": {},
    }
    for split_name in ("train", "validation", "test"):
        sub = df[df["split"] == split_name]
        summary["splits"][split_name] = {
            "rows": int(len(sub)),
            "episodes": int(sub["episode_id"].nunique()),
            "scenarios": dict(sorted(Counter(sub["scenario"]).items())),
            "positive_rows": int(sub[TARGET_COLUMN].sum()),
            "positive_rate": round(float(sub[TARGET_COLUMN].mean()), 4) if len(sub) else 0.0,
        }
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Door 17 quadruped sensor logs.")
    parser.add_argument("--out", default=str(DEFAULT_LOG_PATH), help="Output parquet path.")
    parser.add_argument(
        "--backend",
        choices=("auto", "mujoco_ant", "fallback"),
        default="auto",
        help="Simulation backend (auto prefers MuJoCo Ant-v5, falls back to planar quadruped).",
    )
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--force", action="store_true", help="Regenerate if output exists.")
    args = parser.parse_args(argv)
    out_path = Path(args.out)
    if out_path.exists() and not args.force:
        df = pd.read_parquet(out_path)
        summary = summarize_frame(df)
        gate = validate_episode_logs(df)
        print(json.dumps({"written": False, "path": str(out_path), "summary": summary, "gate": gate["status"]}, indent=2, sort_keys=True))
        return 0
    df = build_log_frame(max_steps=int(args.max_steps), backend=args.backend)
    gate = validate_episode_logs(df)
    write_logs(df, out_path)
    summary = summarize_frame(df)
    print(json.dumps({"written": True, "path": str(out_path), "summary": summary, "gate": gate["status"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
