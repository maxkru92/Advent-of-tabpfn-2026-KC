#!/usr/bin/env python3
"""Door 03b — MDQO Gate-7 Desk Monitor Runner (CLI).

Runs the fail-closed data gate, then the walk-forward desk simulation on the
official chronological test split of Door 15, comparing four control modes:

  1. Unfiltered Raw Signals (No Gate 7) — 100% exposure
  2. Point-Estimate Filter Only (P >= 0.58, no U) — ignores entropy
  3. GBDT Meta-Labeling Gate (HistGradientBoosting) — P >= 0.58
  4. MDQO Gate-7 TabPFN-4 Live (P >= 0.58 & U <= 0.25 + P1..P6)

Outputs
-------
  results/metrics.json (or metrics_offline_demo.json)
  results/timing.json (or timing_offline_demo.json)
  results/live_cache.npz (or live_cache_offline_demo.npz)

Exit codes
----------
  0 — success
  2 — --live requested without a usable TabPFN-4 backend/credential
  3 — fail-closed data gate rejected an input
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
SHARED_DIR = REPO_ROOT / "shared"

sys.path.insert(0, str(DOOR_DIR / "src"))
from mdqo_gate7_engine import (  # noqa: E402
    ControlMode,
    DataGateError,
    DeskMonitorConfig,
    Gate7Verdict,
    LiveTabPFNUnavailable,
    RegimeState,
    check_live_backend,
    load_reference,
    run_data_gate,
    run_desk_monitor,
    save_results,
)


def _fmt_optional(value, fmt: str = ".4f") -> str:
    if value is None:
        return "—"
    return format(value, fmt)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Door 03b — MDQO Gate-7 Desk Monitor")
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--live", action="store_true", help="Run hosted TabPFN-4 API (needs TABPFN_TOKEN in .env)")
    mode_group.add_argument("--offline-demo", action="store_true", help="Run seeded offline surrogate demo")
    parser.add_argument(
        "--data",
        default=str(SHARED_DIR / "datasets" / "door15_rel_vol_regime.parquet"),
        help="Path to Door 15 primary parquet.",
    )
    parser.add_argument(
        "--supporting-data",
        default=str(SHARED_DIR / "datasets" / "door08_tabpfn4_thinking.parquet"),
        help="Path to Door 08 supporting parquet.",
    )
    args = parser.parse_args(argv)

    if args.live:
        try:
            check_live_backend()
        except LiveTabPFNUnavailable as exc:
            print("[run_desk_monitor] LIVE BACKEND UNAVAILABLE: %s" % exc, file=sys.stderr)
            return 2

    # Fail-closed data gate runs before any model call or output write.
    try:
        door15 = pd.read_parquet(args.data)
        door08 = pd.read_parquet(args.supporting_data)
        reference = load_reference()
        data_gate = run_data_gate(door15, door08, reference=reference)
    except DataGateError as exc:
        print("[run_desk_monitor] DATA GATE REJECTED INPUT", file=sys.stderr)
        for reason in exc.reasons:
            print("  - %s" % reason, file=sys.stderr)
        return 3
    except Exception as exc:
        print("[run_desk_monitor] DATA LOAD FAILED: %s" % exc, file=sys.stderr)
        return 3

    ds_ref = reference["door15_rel_vol_regime"]
    feature_cols = list(ds_ref["features"])
    train_rows = int((door15["split"] == "train").sum())
    val_rows = int((door15["split"] == "validation").sum())
    test_rows = int((door15["split"] == "test").sum())
    print(
        "[run_desk_monitor] Data gate PASSED | Dataset: %d rows | Train: %d | Val: %d | Test: %d"
        % (len(door15), train_rows, val_rows, test_rows)
    )

    config = DeskMonitorConfig(
        train_rows=train_rows,
        val_rows=val_rows,
        test_rows=test_rows,
        feature_cols=feature_cols,
        live=bool(args.live),
        random_state=42,
        use_cache=True,
    )

    try:
        results = run_desk_monitor(config, door15, offline_demo=bool(args.offline_demo))
    except LiveTabPFNUnavailable as exc:
        print("[run_desk_monitor] LIVE BACKEND UNAVAILABLE: %s" % exc, file=sys.stderr)
        return 2

    suffix = "_offline_demo" if args.offline_demo else ""
    results_dir = DOOR_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = results_dir / ("metrics%s.json" % suffix)
    timing_path = results_dir / ("timing%s.json" % suffix)
    cache_path = results_dir / ("live_cache%s.npz" % suffix)

    test_ts = door15.loc[door15["split"] == "test", "ts_utc"].astype(str).tolist()
    split_counts = {"train": train_rows, "validation": val_rows, "test": test_rows}
    serialized = save_results(
        results,
        live=bool(args.live),
        metrics_path=metrics_path,
        timing_path=timing_path,
        cache_path=cache_path,
        data_gate=data_gate,
        split_counts=split_counts,
        test_timestamps=test_ts,
        random_state=config.random_state,
    )

    mode_label = "LIVE" if args.live else "OFFLINE-DEMO"
    print("\n[run_desk_monitor] Mode: %s | live_tabpfn_used=%s" % (mode_label, serialized["meta"]["live_tabpfn_used"]))
    print("  Metrics:  %s" % metrics_path.name)
    print("  Timing:   %s" % timing_path.name)
    print("  Cache:    %s" % cache_path.name)
    print()
    for mode, res in results.items():
        gate7_dist = {
            v.value: sum(1 for g in res.gate7_results if g.verdict == v) for v in Gate7Verdict
        }
        regime_dist = {
            s.value: sum(1 for state in res.regime_states if state == s) for s in RegimeState
        }
        print("  %s" % mode.value)
        print(
            "    Full-test: ROC-AUC=%.4f PR-AUC=%.4f Brier=%.4f BSS=%+.4f"
            % (
                res.full_metrics["roc_auc"],
                res.full_metrics["pr_auc"],
                res.full_metrics["brier"],
                res.full_metrics["brier_skill_score"],
            )
        )
        print(
            "    Selected:  n=%d/%d Brier=%s BSS=%s WinRate=%s MaxDD=%.4f AvgCap=%.1f%%"
            % (
                res.n_trades,
                len(res.test_targets),
                _fmt_optional(res.brier),
                _fmt_optional(res.brier_skill_score),
                _fmt_optional(res.selective_win_rate, ".2%") if res.selective_win_rate is not None else "—",
                res.max_drawdown,
                100.0 * res.avg_size_cap,
            )
        )
        print("    Gate7: %s | Regime: %s" % (gate7_dist, regime_dist))
    return 0


if __name__ == "__main__":
    sys.exit(main())
