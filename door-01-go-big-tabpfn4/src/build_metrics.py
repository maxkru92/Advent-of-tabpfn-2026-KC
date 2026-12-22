#!/usr/bin/env python3
"""Door 01 rebuild CLI: prepare data, offline baselines, preflight, live run, assemble.

Examples
--------
    python3 src/build_metrics.py --prepare
    python3 src/build_metrics.py --offline
    python3 src/build_metrics.py --preflight
    python3 src/build_metrics.py --live
    python3 src/build_metrics.py --assemble
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent
for _path in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import config  # noqa: E402
import credit_guard  # noqa: E402
import pipeline  # noqa: E402


def ensure_data(prepare: bool = False, quiet: bool = False) -> tuple:
    manifest_path = config.RESULTS_DIR / "data_manifest.json"
    if not prepare and manifest_path.is_file():
        try:
            datasets = pipeline.load_processed()
            manifest = pipeline.data_manifest(manifest_path)
            if all(sym in manifest.get("symbols", {}) for sym in config.SYMBOL_LADDERS):
                return datasets, manifest
        except Exception:
            pass
    return pipeline.prepare_all(quiet=quiet)


def run_prepare(quiet: bool = False) -> Dict[str, Any]:
    datasets, manifest = pipeline.prepare_all(quiet=quiet)
    contexts = pipeline.build_context_metadata(datasets)
    print("[door01] prepared %s" % ", ".join("%s=%d rows" % (s, len(d)) for s, d in datasets.items()))
    return {"datasets": datasets, "manifest": manifest, "contexts": contexts}


def load_scope() -> Dict[str, Any]:
    """Load the declared live scope (results/live_scope.json), if any."""
    scope_path = config.RESULTS_DIR / "live_scope.json"
    if scope_path.is_file():
        try:
            data = json.loads(scope_path.read_text(encoding="utf-8"))
            return {
                "mode": str(data.get("mode") or "full"),
                "skipped_keys": list(data.get("skipped_keys") or []),
                "reason": str(data.get("reason") or ""),
            }
        except Exception:
            pass
    return {"mode": "full", "skipped_keys": [], "reason": "full planned live scope"}


def load_ledger_state() -> Dict[str, Any]:
    """Read committed spend and completed preflight keys from the credit ledger."""
    ledger_path = config.RESULTS_DIR / "credit_ledger.json"
    if not ledger_path.is_file():
        return {"spent": 0, "completed_keys": []}
    try:
        data = json.loads(ledger_path.read_text(encoding="utf-8"))
    except Exception:
        return {"spent": 0, "completed_keys": []}
    completed = sorted({str(e.get("key")) for e in data.get("entries", []) if e.get("status") == "ok"})
    return {"spent": int(data.get("spent", 0)), "completed_keys": completed}


def run_offline(quiet: bool = False) -> Dict[str, Any]:
    datasets, manifest = ensure_data(prepare=False, quiet=quiet)
    offline, full_probas = pipeline.run_offline_baselines(datasets, quiet=quiet)
    pipeline.save_offline_cache(offline, full_probas)
    preflight = None
    preflight_path = config.RESULTS_DIR / "preflight.json"
    if preflight_path.is_file():
        preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    payload = pipeline.assemble_metrics(datasets, manifest, offline, full_probas, preflight=preflight, live_scope=load_scope())
    path = pipeline.write_metrics(payload)
    print("[door01] wrote %s (live_tabpfn_used=%s)" % (path, payload["meta"]["live_tabpfn_used"]))
    return payload


def run_preflight() -> Dict[str, Any]:
    datasets, manifest = ensure_data(prepare=False, quiet=True)
    contexts = pipeline.build_context_metadata(datasets)
    ledger_state = load_ledger_state()
    scope = load_scope()
    preflight = credit_guard.build_preflight(
        contexts,
        committed_credits=ledger_state["spent"],
        completed_keys=ledger_state["completed_keys"],
        skipped_keys=scope["skipped_keys"],
    )
    pipeline._write_json(config.RESULTS_DIR / "preflight.json", preflight)
    usage = preflight["usage"]
    print("[door01] usage: used=%d limit=%d remaining=%d resets=%s" % (usage["used"], usage["limit"], usage["remaining"], usage.get("resets_utc")))
    print("[door01] v3.5_default offered: %s" % preflight["v35_available"])
    print(
        "[door01] cap=%d safe_cap=%d committed=%d available_to_spend=%d remaining_plan_quoted=%d daily_limit=%d total_quoted=%d full_quote_max=%d"
        % (
            preflight["cap"],
            preflight["safe_cap"],
            preflight["committed_credits"],
            preflight["available_to_spend"],
            preflight["remaining_plan_quoted"],
            preflight.get("daily_limit", 0),
            preflight["total_quoted"],
            preflight["full_quote_max"],
        )
    )
    for quote in preflight["quotes"]:
        print(
            "[door01] quote %-22s %-10s n_train=%-8d n_test=%-7d n=%d est=%d pricing=%s"
            % (
                quote["key"],
                quote["model_path"],
                quote["n_train"],
                quote["n_test"],
                quote["n_estimators"],
                quote["estimated_cost"],
                quote["pricing_version"],
            )
        )
    print("[door01] preflight ok=%s checks=%s" % (preflight["ok"], preflight["checks"]))
    if not preflight["ok"]:
        try:
            credit_guard.assert_preflight_ok(preflight)
        except credit_guard.CreditGuardError as exc:
            print("[door01] ERROR: %s" % exc, file=sys.stderr)
    return preflight


def run_live(quiet: bool = False, force_assemble: bool = True, live_keys: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    datasets, manifest = ensure_data(prepare=False, quiet=quiet)
    preflight_path = config.RESULTS_DIR / "preflight.json"
    scope = load_scope()
    if preflight_path.is_file():
        preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    else:
        preflight = run_preflight()
    state = pipeline.run_live(
        datasets,
        preflight,
        quiet=quiet,
        only_keys=list(live_keys) if live_keys else None,
        skip_keys=scope["skipped_keys"],
    )
    print(
        "[door01] live run: new_api_calls=%d cache_hits=%d retries=%d actual_used=%d planned=%d skipped=%d"
        % (state["new_calls"], state["cache_hits"], state["retries"], state["spent_actual"], state["planned"], len(state["skipped_keys"]))
    )
    if state["new_calls"] == 0:
        print("[door01] cache complete: 0 new API calls")
    if force_assemble:
        payload = run_assemble(quiet=quiet)
        return {"state": state, "payload": payload}
    return {"state": state}


def run_assemble(quiet: bool = False) -> Dict[str, Any]:
    datasets, manifest = ensure_data(prepare=False, quiet=quiet)
    offline, full_probas = pipeline.load_offline_cache()
    preflight = None
    preflight_path = config.RESULTS_DIR / "preflight.json"
    if preflight_path.is_file():
        preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    payload = pipeline.assemble_metrics(datasets, manifest, offline, full_probas, preflight=preflight, live_scope=load_scope())
    path = pipeline.write_metrics(payload)
    print("[door01] assembled %s (live_tabpfn_used=%s, keys %d/%d)" % (
        path,
        payload["meta"]["live_tabpfn_used"],
        payload["meta"]["live_cache"]["keys_found"],
        payload["meta"]["live_cache"]["keys_expected"],
    ))
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Door 01 Binance Vision rebuild pipeline")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prepare", action="store_true", help="download + verify Binance zips, build features, write manifest")
    group.add_argument("--offline", action="store_true", help="fit HistGB/LogReg/climatology baselines and write metrics.json")
    group.add_argument("--preflight", action="store_true", help="free preflight: api usage + available models + cost quotes")
    group.add_argument("--live", action="store_true", help="guarded, cached live TabPFN-4 / TabPFN-3.5 fits")
    group.add_argument("--assemble", action="store_true", help="rebuild metrics.json from cached predictions (0 API calls)")
    group.add_argument("--offline-then-preflight", action="store_true", help="offline baselines followed by preflight quotes")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--live-keys",
        default=None,
        help="comma-separated preflight keys to run in this order, e.g. 'BTCUSDT|v4|1M,BTCUSDT|v3.5|1M,ETHUSDT|v4|100k'",
    )
    args = parser.parse_args(argv)
    started = time.perf_counter()
    if args.prepare:
        run_prepare(quiet=args.quiet)
    elif args.offline:
        run_offline(quiet=args.quiet)
    elif args.preflight:
        run_preflight()
    elif args.live:
        live_keys = [part.strip() for part in args.live_keys.split(",") if part.strip()] if args.live_keys else None
        run_live(quiet=args.quiet, live_keys=live_keys)
    elif args.assemble:
        run_assemble(quiet=args.quiet)
    elif args.offline_then_preflight:
        run_offline(quiet=args.quiet)
        run_preflight()
    else:
        parser.print_help()
        return 0
    print("[door01] done in %.1fs" % (time.perf_counter() - started))
    return 0


if __name__ == "__main__":
    sys.exit(main())
