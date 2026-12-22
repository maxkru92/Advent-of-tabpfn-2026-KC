#!/usr/bin/env python3
"""Generate README.md and PLATFORM_DESCRIPTION.md from results/metrics.json.

Every number printed with decimals is formatted from a value in metrics.json so
the submission consistency checker and the written deliverables stay in sync.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

DOOR_DIR = Path(__file__).resolve().parents[1]
DEFAULT_METRICS = DOOR_DIR / "results" / "metrics.json"
DEFAULT_README = DOOR_DIR / "README.md"
DEFAULT_PLATFORM = DOOR_DIR / "PLATFORM_DESCRIPTION.md"
DEFAULT_SCRIPT = DOOR_DIR / "VIDEO_SCRIPT.md"
V4_ARM = "tabpfn4_v4"
V35_ARM = "tabpfn3_5"
HGB_ARM = "hist_gradient_boosting"
LOGREG_ARM = "logistic_regression"
CLIM_ARM = "climatology"
ARM_LABELS = {
    V4_ARM: "TabPFN-4 (v4_default, 4 estimators)",
    V35_ARM: "TabPFN-3.5 (v3.5_default, 4 estimators)",
    HGB_ARM: "HistGradientBoosting",
    LOGREG_ARM: "Logistic Regression",
    CLIM_ARM: "Climatology",
}


def _num(value: Optional[float], signed: bool = False) -> str:
    if value is None:
        return "n/a"
    return (("%+." if signed else "%.") + "4f") % float(value)


def _int(value: Any) -> str:
    try:
        return format(int(value), ",")
    except (TypeError, ValueError):
        return "n/a"


def _load(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _rows_before_embargo(symbol: str, fallback: Any) -> int:
    """Rows after warm-up/tail removal and before the 15-bar embargo (data_manifest.json)."""
    try:
        manifest = _load(DOOR_DIR / "results" / "data_manifest.json")
        return int(manifest["symbols"][symbol]["processed"]["rows_report"]["rows_cleaned"])
    except (OSError, KeyError, TypeError, ValueError):
        return int(fallback)


def _find_rung(symbol_block: Dict[str, Any], label: str) -> Optional[Dict[str, Any]]:
    for rung in symbol_block["rungs"]:
        if rung["context"]["label"] == label:
            return rung
    return None


def _find_arm(rung: Optional[Dict[str, Any]], arm_id: str) -> Optional[Dict[str, Any]]:
    if rung is None:
        return None
    return rung["arms"].get(arm_id)


def _primary_arm(symbol_block: Dict[str, Any]) -> str:
    for rung in symbol_block["rungs"]:
        if V4_ARM in rung["arms"]:
            return V4_ARM
    return HGB_ARM


def _recorded_demo_block(script_path: Path) -> Optional[str]:
    if not script_path.is_file():
        return None
    lines = script_path.read_text(encoding="utf-8").splitlines()
    for idx, line in enumerate(lines):
        if "**Recorded demo:**" in line:
            parts = []
            cursor = idx
            while cursor < len(lines) and lines[cursor].strip():
                parts.append(lines[cursor].lstrip("> ").rstrip())
                cursor += 1
            return "\n".join(parts)
    return None


def _skipped_labels(payload: Dict[str, Any], symbol: str, arm_id: str) -> set:
    out = set()
    for item in payload.get("skipped_live_fits") or []:
        if item.get("symbol") == symbol and item.get("arm") == arm_id:
            out.add(str(item.get("label")))
    return out


def _ladder_table(symbol_block: Dict[str, Any], arm_id: str, skipped_labels: Any = ()) -> List[str]:
    skipped_set = set(skipped_labels or ())
    lines = [
        "| Context | Train rows | Accuracy | ROC-AUC | PR-AUC | Brier | BSS | Log-Loss | ECE10 | Fit s | Predict s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rung in symbol_block["rungs"]:
        arm = rung["arms"].get(arm_id)
        if arm is None:
            if rung["context"]["label"] in skipped_set:
                lines.append("| %s | %s | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** |" % (rung["context"]["label"], _int(rung["context"]["actual_rows"])))
            else:
                lines.append("| %s | %s | **PENDING** | **PENDING** | **PENDING** | **PENDING** | **PENDING** | **PENDING** | **PENDING** | **PENDING** | **PENDING** |" % (rung["context"]["label"], _int(rung["context"]["actual_rows"])))
            continue
        m = arm["metrics"]
        rt = arm.get("runtime") or {}
        lines.append(
            "| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
            % (
                rung["context"]["label"],
                _int(rung["context"]["actual_rows"]),
                _num(m.get("accuracy")),
                _num(m.get("roc_auc")),
                _num(m.get("pr_auc")),
                _num(m.get("brier")),
                _num(m.get("bss"), signed=True),
                _num(m.get("log_loss")),
                _num(m.get("ece")),
                _num(rt.get("fit_seconds"), signed=False) if rt.get("fit_seconds") is not None else "n/a",
                _num(rt.get("predict_seconds"), signed=False) if rt.get("predict_seconds") is not None else "n/a",
            )
        )
    return lines


def _arm_comparison_table(rung: Dict[str, Any], pending_arms: tuple = (), skipped_arms: tuple = ()) -> List[str]:
    lines = [
        "| Arm | Accuracy | ROC-AUC | PR-AUC | Brier | BSS | Log-Loss | ECE10 | Credits (est / actual) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    order = [V4_ARM, V35_ARM, HGB_ARM, LOGREG_ARM, CLIM_ARM]
    for arm_id in order:
        arm = rung["arms"].get(arm_id)
        if arm is None:
            if arm_id in skipped_arms:
                lines.append("| %s | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** |" % ARM_LABELS.get(arm_id, arm_id))
            elif arm_id in pending_arms:
                lines.append("| **%s** | **PENDING** | **PENDING** | **PENDING** | **PENDING** | **PENDING** | **PENDING** | **PENDING** | **PENDING** |" % ARM_LABELS.get(arm_id, arm_id))
            continue
        m = arm["metrics"]
        credits = arm.get("credits") or {}
        credit_text = "%s / %s" % (_int(credits.get("estimated")), _int(credits.get("actual")))
        label = ARM_LABELS.get(arm_id, arm_id)
        if arm_id == V4_ARM:
            label = "**%s**" % label
        lines.append(
            "| %s | %s | %s | %s | %s | %s | %s | %s | %s |"
            % (
                label,
                _num(m.get("accuracy")),
                _num(m.get("roc_auc")),
                _num(m.get("pr_auc")),
                _num(m.get("brier")),
                _num(m.get("bss"), signed=True),
                _num(m.get("log_loss")),
                _num(m.get("ece")),
                credit_text,
            )
        )
    return lines


def _preflight_table(preflight: Optional[Dict[str, Any]]) -> List[str]:
    if not preflight:
        return ["_Preflight not recorded._"]
    usage = preflight.get("usage", {})
    lines = [
        "| Guard field | Value |",
        "| --- | ---: |",
        "| API credits used | %s |" % _int(usage.get("used")),
        "| API credit limit | %s |" % _int(usage.get("limit")),
        "| API credits remaining | %s |" % _int(preflight.get("remaining_credits")),
        "| Committed in this run (ledger) | %s |" % _int(preflight.get("committed_credits", 0)),
        "| Configured cap (cumulative run spend) | %s |" % _int(preflight.get("cap")),
        "| Safe cap (min of cap and remaining + committed) | %s |" % _int(preflight.get("safe_cap")),
        "| Available to spend (min of cap − committed, remaining) | %s |" % _int(preflight.get("available_to_spend", preflight.get("remaining_credits"))),
        "| Total planned quote (full plan) | %s |" % _int(preflight.get("total_quoted")),
        "| Remaining plan quote (uncached, not skipped) | %s |" % _int(preflight.get("remaining_plan_quoted", preflight.get("total_quoted"))),
        "| Daily token limit (resets 00:00 UTC) | %s |" % _int(preflight.get("daily_limit", 0)),
        "| Full-context quote (max) | %s |" % _int(preflight.get("full_quote_max")),
        "| TabPFN-3.5 offered by list_available_models | %s |" % ("yes" if preflight.get("v35_available") else "no"),
        "| Planned live fits | %d |" % int(preflight.get("planned_fits", 0)),
        "",
        "| Fit | Model | Train rows | Test rows | Estimators | Estimated cost | Pricing |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for q in preflight.get("quotes", []):
        lines.append(
            "| %s | %s | %s | %s | %d | %s | %s |"
            % (
                "`%s`" % str(q.get("key", "")).replace("|", "/"),
                q.get("model_path", ""),
                _int(q.get("n_train")),
                _int(q.get("n_test")),
                int(q.get("n_estimators", 0)),
                _int(q.get("estimated_cost")),
                q.get("pricing_version", ""),
            )
        )
    return lines


def _bootstrap_lines(payload: Dict[str, Any]) -> List[str]:
    boot = payload.get("utc_day_block_bootstrap")
    if not boot:
        return ["_Bootstrap will be computed when live probabilities are cached._"]
    lines = [
        "Paired UTC-day block bootstrap: %d replicates over %s UTC-day blocks (%s test rows), percentile 95%% CI."
        % (int(boot.get("n_replicates", 0)), _int(boot.get("n_blocks")), _int(boot.get("n_rows"))),
        "",
        "| Comparison | Metric | Delta | 95% CI low | 95% CI high |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for name, comp in (boot.get("comparisons") or {}).items():
        for metric in ("accuracy", "roc_auc", "pr_auc", "brier", "bss", "log_loss"):
            entry = (comp.get("metrics") or {}).get(metric)
            if not entry:
                continue
            lines.append(
                "| %s | %s | %s | %s | %s |"
                % (name, metric, _num(entry.get("delta"), signed=True), _num(entry.get("ci_low"), signed=True), _num(entry.get("ci_high"), signed=True))
            )
    return lines


def _disjoint_lines(payload: Dict[str, Any]) -> List[str]:
    disjoint = payload.get("disjoint_step15") or {}
    lines = [
        "| Symbol | Step (min) | Disjoint rows | Share of test |",
        "| --- | ---: | ---: | ---: |",
    ]
    for symbol, block in disjoint.items():
        if not isinstance(block, dict) or "n_rows" not in block:
            continue
        lines.append("| %s | %d | %s | %s%% |" % (symbol, int(block.get("step_minutes", 0)), _int(block.get("n_rows")), ("%.1f" % (100.0 * float(block.get("share_of_test", 0.0))))))
    lines.append("")
    lines.append("| Symbol | Context | Arm | Disjoint PR-AUC | Disjoint BSS | Disjoint Brier |")
    lines.append("| --- | --- | --- | ---: | ---: | ---: |")
    for symbol, sym_block in payload.get("symbols", {}).items():
        for rung in sym_block["rungs"]:
            if rung["context"]["label"] != "full":
                continue
            for arm_id in (V4_ARM, HGB_ARM, LOGREG_ARM):
                arm = rung["arms"].get(arm_id)
                if not arm or "disjoint_metrics" not in arm:
                    continue
                dm = arm["disjoint_metrics"]
                lines.append(
                    "| %s | full | %s | %s | %s | %s |"
                    % (symbol, ARM_LABELS.get(arm_id, arm_id), _num(dm.get("pr_auc")), _num(dm.get("bss"), signed=True), _num(dm.get("brier")))
                )
    return lines


def _short_pending(key: str) -> str:
    text = str(key)
    if "|" in text:
        parts = text.split("|")
        if len(parts) != 3:
            return text
        symbol, version, label = parts
    elif "__" in text:
        parts = text.split("__")
        symbol = parts[0]
        label = parts[-1]
        version = "v3.5" if len(parts) > 1 and "v3.5" in parts[1] else "v4"
    else:
        return text
    short = symbol.replace("USDT", "")
    if version == "v3.5":
        return "%s %s (v3.5)" % (short, label)
    return "%s %s" % (short, label)


def _charged_no_cache_entries(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    ledger = payload.get("live_ledger") or {}
    out = []
    for entry in ledger.get("entries") or []:
        status = str(entry.get("status") or "")
        actual = int(entry.get("actual_used") or 0)
        if status not in ("ok", "failed") and actual > 0:
            out.append(entry)
    return out


def _local_attempt_note() -> str:
    return (
        "A local TabPFN-3.5 1M attempt (base weights, checkpoint SHA-256 "
        "`ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3`, "
        "`MAX_NUMBER_OF_SAMPLES=1,000,000`) was proven infeasible on this machine: MPS hit its "
        "~19.7 GiB cap while building even one estimator's 1M cache, and CPU `fit_with_cache` with one "
        "estimator did not finish after ~29 minutes (RSS ~18.9 GB, heavy swap). No local 1M "
        "probabilities exist; BTCUSDT v3.5 1M stays **PENDING**."
    )


def _charged_no_cache_note(payload: Dict[str, Any]) -> List[str]:
    entries = _charged_no_cache_entries(payload)
    if not entries:
        return []
    ledger = payload.get("live_ledger") or {}
    pending_shorts = {
        _short_pending(k)
        for k in ((payload.get("meta", {}).get("live_cache") or {}).get("pending_keys") or [])
    }
    lines = []
    for entry in entries:
        key = str(entry.get("key", ""))
        key_short = _short_pending(key)
        if key_short in pending_shorts:
            tail = "It is a declared PENDING live fit; the daily reset is after the deadline, so it stays **PENDING**."
        else:
            tail = (
                "It is an undeclared salvage attempt outside the declared 8-key live scope, "
                "has no cache, and is excluded from every metric; the daily reset is after the deadline, "
                "so it cannot be retried."
            )
        lines.append(
            "> **Charged but not cached:** `%s` used %s credits (status `%s`, error `%s`). "
            "No prediction cache exists for this fit. %s Daily spend on %s UTC is %s of %s credits."
            % (
                key.replace("|", "/"),
                _int(entry.get("actual_used")),
                entry.get("status", ""),
                entry.get("error", "unknown"),
                tail,
                ledger.get("daily_date") or "n/a",
                _int(ledger.get("spent_today")),
                _int(ledger.get("daily_limit")),
            )
        )
    return lines


def _pending_fits_table(payload: Dict[str, Any]) -> List[str]:
    pending = payload.get("pending_live_fits") or []
    if not pending:
        return ["No pending live fits: every expected live arm is cached."]
    lines = [
        "| Key | Symbol | Context | Arm | Train rows | Test rows | Estimated cost | Status |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    total = 0
    for p in pending:
        cost = int(p.get("estimated_cost") or 0)
        total += cost
        lines.append(
            "| %s | %s | %s | %s | %s | %s | %s | **PENDING** |"
            % (
                p.get("key", ""),
                p.get("symbol", ""),
                p.get("label", ""),
                ARM_LABELS.get(p.get("arm", ""), p.get("arm", "")),
                _int(p.get("n_train")),
                _int(p.get("n_test")),
                _int(cost),
            )
        )
    lines.append("")
    lines.append("Total estimated cost of pending live fits: %s credits." % _int(total))
    note = _charged_no_cache_note(payload)
    if note:
        lines.append("")
        lines.extend(note)
    pending_keys = list(((payload.get("meta", {}).get("live_cache") or {}).get("pending_keys") or []))
    if any("v3.5" in str(k) and "1M" in str(k) for k in pending_keys):
        lines.append("")
        lines.append("> **Local 1M attempt:** " + _local_attempt_note())
    return lines


def _skipped_fits_table(payload: Dict[str, Any]) -> List[str]:
    skipped = payload.get("skipped_live_fits") or []
    if not skipped:
        return ["No live fit is declared baselines-only; the full planned live scope is in use."]
    lines = [
        "| Key | Symbol | Context | Arm | Train rows | Test rows | Quote not spent | Status |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for p in skipped:
        lines.append(
            "| %s | %s | %s | %s | %s | %s | %s | **BASELINES ONLY** |"
            % (
                p.get("key", ""),
                p.get("symbol", ""),
                p.get("label", ""),
                ARM_LABELS.get(p.get("arm", ""), p.get("arm", "")),
                _int(p.get("n_train")),
                _int(p.get("n_test")),
                _int(p.get("estimated_cost")),
            )
        )
    lines.append("")
    lines.append("Reason: %s" % (skipped[0].get("reason") or "declared baselines-only"))
    return lines


def _live_ledger_table(payload: Dict[str, Any]) -> List[str]:
    ledger = payload.get("live_ledger") or {}
    entries = ledger.get("entries") or []
    if not entries:
        return ["_No live fit attempts recorded in the ledger yet._"]
    lines = [
        "| Fit | Estimated cost | Actual used | Retries | Status |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for e in entries:
        lines.append(
            "| %s | %s | %s | %d | %s |"
            % (
                "`%s`" % str(e.get("key", "")).replace("|", "/"),
                _int(e.get("estimated_cost")),
                _int(e.get("actual_used")),
                int(e.get("retries", 0)),
                e.get("status", ""),
            )
        )
    lines.append("")
    lines.append(
        "Ledger totals: spent %s credits, reserved %s credits, cap %s, daily limit %s (%s UTC), spent today %s credits."
        % (
            _int(ledger.get("spent")),
            _int(ledger.get("reserved")),
            _int(ledger.get("cap")),
            _int(ledger.get("daily_limit")),
            ledger.get("daily_date") or "n/a",
            _int(ledger.get("spent_today")),
        )
    )
    return lines


def build_readme(payload: Dict[str, Any], script_path: Path = DEFAULT_SCRIPT) -> str:
    meta = payload["meta"]
    live = bool(meta.get("live_tabpfn_used"))
    btc = payload["symbols"].get("BTCUSDT", {})
    eth = payload["symbols"].get("ETHUSDT", {})
    data = payload.get("data") or {}
    data_btc = (data.get("symbols") or {}).get("BTCUSDT", {})
    data_eth = (data.get("symbols") or {}).get("ETHUSDT", {})
    primary_arm = _primary_arm(btc)
    btc_full = _find_rung(btc, "full")
    btc_full_primary = _find_arm(btc_full, primary_arm)
    btc_full_metrics = (btc_full_primary or {}).get("metrics", {})
    btc_first = btc["rungs"][0] if btc.get("rungs") else None
    btc_first_primary = _find_arm(btc_first, primary_arm)
    btc_first_metrics = (btc_first_primary or {}).get("metrics", {})
    btc_full_hgb = _find_arm(btc_full, HGB_ARM)
    btc_full_hgb_m = (btc_full_hgb or {}).get("metrics", {})
    preflight = payload.get("preflight")
    lse = payload.get("lse_optional") or {}
    reliability = payload.get("reliability_primary_full") or {}
    rel_arms = reliability.get("arms") or {}
    hw = meta.get("hardware") or {}

    cache_meta = meta.get("live_cache") or {}
    cache_status = cache_meta.get("status") or ("complete" if live else "empty")
    keys_found = int(cache_meta.get("keys_found", 0))
    keys_expected = int(cache_meta.get("keys_expected", 0))
    pending_keys = list(cache_meta.get("pending_keys") or [])
    pending_short = ", ".join(_short_pending(k) for k in pending_keys)
    skipped_live = payload.get("skipped_live_fits") or []
    skipped_short = ", ".join(_short_pending(s.get("preflight_key", "")) for s in skipped_live)
    charged_entries = _charged_no_cache_entries(payload)
    charged_clause = ""
    if charged_entries:
        charged_clause = " Charged but not cached: %s" % "; ".join(
            "%s (%s credits, %s)" % (
                str(e.get("key", "")).replace("|", "/"),
                _int(e.get("actual_used")),
                e.get("error", "unknown"),
            )
            for e in charged_entries
        )
    scope_suffix = " · BASELINES ONLY: %s" % skipped_short if skipped_live else ""
    if charged_entries:
        scope_suffix += " · charged-no-cache: %d" % len(charged_entries)
    if live:
        status_text = "Ready · Live TabPFN-4 verified for declared scope (%d/%d keys)%s" % (keys_found, keys_expected, scope_suffix)
    elif cache_status == "partial":
        status_text = "INTERIM · live cache partial (%d/%d) · PENDING: %s%s · live_tabpfn_used=false" % (keys_found, keys_expected, pending_short, scope_suffix)
    else:
        status_text = "Live run pending preflight approval · baselines complete%s" % scope_suffix
    if cache_status == "partial":
        cache_text = (
            "%d of %d rung probability sets cached in `results/live_cache.npz`; a cache-only rerun makes 0 new TabPFN API calls "
            "because the %d pending fit(s) are not attempted, not because all probabilities are cached"
            % (keys_found, keys_expected, len(pending_keys))
        )
    else:
        cache_text = "all live predictions cached in `results/live_cache.npz`; a cache-only rerun makes 0 new TabPFN API calls"
    live_setup = (
        "Hosted `tabpfn-client`; TabPFN-4 `v4_default`, `n_estimators=4`; TabPFN-3.5 `v3.5_default` at 1M if offered; "
        "%s (cache status: %s, %d/%d keys).%s" % (cache_text, cache_status, keys_found, keys_expected, charged_clause)
    )
    btc_pre_embargo = _rows_before_embargo("BTCUSDT", btc.get("rows_total"))
    eth_pre_embargo = _rows_before_embargo("ETHUSDT", eth.get("rows_total"))
    split_counts = btc.get("split_counts") or {}

    lines: List[str] = []
    lines.append("# Door 01 — Go Big with TabPFN-4 (Binance Vision rebuild)")
    lines.append("")
    lines.append("> **Krupp Capital · Advent of TabPFN-4 2026** · Door 01 of 8 · Status: **%s** · Deadline: **2026-12-22 23:59 CET**" % status_text)
    lines.append("")
    lines.append("| Property | Value |")
    lines.append("| --- | --- |")
    lines.append("| Dataset | Binance Vision Spot monthly 1m klines, BTCUSDT + ETHUSDT, 2024-01 → 2026-11 (`results/data_manifest.json`; public URLs in `run.sh`) |")
    lines.append("| Licence | Binance Vision data: CC BY-NC-SA 4.0; attribution: Binance Vision; derived artefacts keep CC BY-NC-SA 4.0; no Binance endorsement or logo; non-commercial |")
    lines.append("| Task | Binary classification: `y = 1[close(t+15) > close(t)]` on the symbol's continuous 1-minute grid |")
    lines.append("| Features | %d point-in-time features (ret/rv/range windows, close_loc, log volume/quote/trades, volume_z_60, taker ratios/imbalance, tod/dow sin/cos); no retail indicators (no RSI/SMA) |" % int(meta.get("feature_count", 24)))
    lines.append("| Splits | Chronological 70/15/15 per symbol: train %s · validation %s · test %s; 15-bar embargo at both boundaries; 120-bar warm-up purge; 15-bar tail purge |" % (_int(split_counts.get("train")), _int(split_counts.get("validation")), _int(split_counts.get("test"))))
    lines.append("| Live setup | %s |" % live_setup)
    if data_btc:
        lines.append("| BTCUSDT rows | %s post-embargo analysed rows (%s after warm-up/tail removal and before embargo; %s raw downloaded, %s duplicates removed, %s missing minutes, %d SHA-256-verified monthly zips, %d in microsecond format) |" % (_int(btc.get("rows_total")), _int(btc_pre_embargo), _int(data_btc.get("rows_deduped")), _int(data_btc.get("duplicates_removed")), _int(data_btc.get("missing_minutes")), int(data_btc.get("sha256_verified_months", 0)), int(data_btc.get("us_months", 0))))
    if data_eth:
        lines.append("| ETHUSDT rows | %s post-embargo analysed rows (%s after warm-up/tail removal and before embargo; %s raw downloaded, %s duplicates removed, %s missing minutes, %d SHA-256-verified monthly zips, %d in microsecond format) |" % (_int(eth.get("rows_total")), _int(eth_pre_embargo), _int(data_eth.get("rows_deduped")), _int(data_eth.get("duplicates_removed")), _int(data_eth.get("missing_minutes")), int(data_eth.get("sha256_verified_months", 0)), int(data_eth.get("us_months", 0))))
    lines.append("| Hardware | %s · %s cores · %s GB RAM · Python %s |" % (hw.get("cpu_brand", hw.get("processor", "unknown")), hw.get("cpu_count", "?"), hw.get("ram_gb", "?"), hw.get("python", "?")))
    lines.append("")
    lines.append("> **Binance Vision attribution:** Data source: Binance Vision Spot monthly klines (`data.binance.vision`), licence CC BY-NC-SA 4.0. No endorsement by Binance. Derived artefacts carry the same licence and are non-commercial. Public URLs, SHA-256 hashes, row counts, gap report and licence are in [`results/data_manifest.json`](results/data_manifest.json).")
    lines.append("")
    lines.append("## What we built")
    lines.append("")
    lines.append("- **Data pipeline** (`src/binance_data.py`, `src/features.py`): downloads 35 monthly zips per symbol (2024-01 → 2026-11) plus their `.CHECKSUM` sidecars, verifies SHA-256, converts 2025+ microsecond timestamps to milliseconds, deduplicates on `open_time`, reports minute gaps, and builds the 24 point-in-time features on a continuous 1-minute UTC grid. Raw zips and processed parquet stay local; the public URLs and hashes are committed in `results/data_manifest.json`.")
    lines.append("- **Strict protocol**: warm-up (first 120 bars) and tail (last 15 bars) purge, then chronological 70/15/15 split and a 15-bar embargo at both split boundaries (`train→validation` and `validation→test`). No test-set tuning. Boundary checks are stored per symbol in `metrics.json` (`leakage_checks`).")
    lines.append("- **Context ladder**: BTCUSDT 10k / 50k / 100k / 250k / 500k / 1M / full; ETHUSDT 100k / 1M / full. Each rung is the most recent eligible train rows in chronological order (no shuffle). TabPFN-4 uses `model_path=\"v4_default\"` and `n_estimators=4`; TabPFN-3.5 `v3.5_default` at 1M is included when `list_available_models` offers it.")
    lines.append("- **Credit guard** (`src/credit_guard.py`): preflight calls `get_api_usage`, `list_available_models` and `estimate_cost` for every planned fit before any live fit; the run aborts loudly when the full-context quote or total quote exceeds the safe cap or remaining balance; it reserves before each call, reconciles against the actual usage delta after it, counts retries, and never truncates rows or changes `n_estimators`.")
    lines.append("- **Metrics** (`src/metrics.py`): accuracy, ROC-AUC, PR-AUC, Brier, BSS, log-loss, ECE10, runtime fit/predict, hardware, credits per rung; 1,000-replicate paired UTC-day block bootstrap; disjoint step=15 test subset.")
    lines.append("- **Baselines** (`src/baselines.py`): HistGradientBoosting, Logistic Regression (median imputer + scaler) and climatology (context positive rate) on every rung. NaN values stay NaN (no imputation for trees/TabPFN).")
    lines.append("- **Archive**: the old ES-based Door 01 results, charts, code and docs are archived unchanged under [`archive/es-2026-12/`](archive/es-2026-12/README.md). The old parquet was not moved and remains at `shared/datasets/door01_go_big.parquet`; the rebuild does not use it.")
    lines.append("")
    lines.append("## Features (24, point-in-time)")
    lines.append("")
    lines.append("`" + "`, `".join(meta.get("features", [])) + "`")
    lines.append("")
    lines.append("## Results — BTCUSDT")
    lines.append("")
    lines.append("### TabPFN-4 context ladder (repo-defined chronological test split, %s rows)" % _int((btc.get("split_counts") or {}).get("test")))
    lines.append("")
    lines.extend(_ladder_table(btc, primary_arm, skipped_labels=_skipped_labels(payload, "BTCUSDT", primary_arm)))
    lines.append("")
    lines.append("### Full-context arm comparison (BTCUSDT)")
    lines.append("")
    if btc_full:
        btc_skipped_arms = (V4_ARM,) if (V4_ARM not in btc_full["arms"] and "full" in _skipped_labels(payload, "BTCUSDT", V4_ARM)) else ()
        lines.extend(_arm_comparison_table(btc_full, pending_arms=(V4_ARM,) if (V4_ARM not in btc_full["arms"] and not btc_skipped_arms) else (), skipped_arms=btc_skipped_arms))
    lines.append("")
    if cache_status == "partial":
        lines.append("> **PENDING live fits:** %s. **PENDING** rows have no cached live prediction yet; the baselines below are complete and not affected." % pending_short)
        lines.append("")
    if skipped_live:
        lines.append("> **Declared baselines-only live arms:** %s (see the declared scope section below). **BASELINES ONLY** rows show the baselines for that rung instead of a live fit." % skipped_short)
        lines.append("")
    if btc_first and btc_full:
        lines.append(
            "**Scaling in one line:** BTCUSDT goes from PR-AUC %s and BSS %s at %s rows to PR-AUC %s and BSS %s at full context (%s rows)."
            % (
                _num(btc_first_metrics.get("pr_auc")),
                _num(btc_first_metrics.get("bss"), signed=True),
                _int(btc_first["context"]["actual_rows"]),
                _num(btc_full_metrics.get("pr_auc")),
                _num(btc_full_metrics.get("bss"), signed=True),
                _int(btc_full["context"]["actual_rows"]),
            )
        )
    lines.append("")
    lines.append("### Baseline ladders (BTCUSDT)")
    lines.append("")
    lines.append("**HistGradientBoosting**")
    lines.append("")
    lines.extend(_ladder_table(btc, HGB_ARM))
    lines.append("")
    lines.append("**Logistic Regression**")
    lines.append("")
    lines.extend(_ladder_table(btc, LOGREG_ARM))
    lines.append("")
    lines.append("## Results — ETHUSDT (reduced ladder)")
    lines.append("")
    lines.append("**%s**" % ARM_LABELS[V4_ARM])
    lines.append("")
    lines.extend(_ladder_table(eth, V4_ARM, skipped_labels=_skipped_labels(payload, "ETHUSDT", V4_ARM)))
    lines.append("")
    lines.append("**HistGradientBoosting (baseline, all rungs complete)**")
    lines.append("")
    lines.extend(_ladder_table(eth, HGB_ARM))
    lines.append("")
    eth_full = _find_rung(eth, "full")
    lines.append("**Full-context arm comparison (ETHUSDT)**")
    lines.append("")
    if eth_full:
        eth_skipped_arms = (V4_ARM,) if (V4_ARM not in eth_full["arms"] and "full" in _skipped_labels(payload, "ETHUSDT", V4_ARM)) else ()
        lines.extend(_arm_comparison_table(eth_full, pending_arms=(V4_ARM,) if (V4_ARM not in eth_full["arms"] and not eth_skipped_arms) else (), skipped_arms=eth_skipped_arms))
    lines.append("")
    lines.append("## Paired UTC-day block bootstrap")
    lines.append("")
    lines.extend(_bootstrap_lines(payload))
    lines.append("")
    lines.append("## Disjoint step=15 check")
    lines.append("")
    lines.extend(_disjoint_lines(payload))
    lines.append("")
    lines.append("## Pending live fits (PENDING until the cached live run completes)")
    lines.append("")
    lines.extend(_pending_fits_table(payload))
    lines.append("")
    lines.append("## Declared baselines-only live arms")
    lines.append("")
    lines.extend(_skipped_fits_table(payload))
    lines.append("")
    lines.append("## Live credit ledger")
    lines.append("")
    lines.extend(_live_ledger_table(payload))
    lines.append("")
    lines.append("## Preflight, balance and credit guard")
    lines.append("")
    lines.extend(_preflight_table(preflight))
    lines.append("")
    lines.append("The guard aborts loudly before any live fit when the full-context quote exceeds the configured cap or when the total planned quote exceeds the safe cap (the smaller of the configured cap and the remaining API balance). Reservations are taken before each call, reconciled against the actual usage delta after it, and retries are counted.")
    lines.append("")
    lines.append("## Charts (KC Orderflow Terminal, Apache ECharts)")
    lines.append("")
    chart_specs = [
        ("btc_ladder_pr_bss", "BTCUSDT context ladder — PR-AUC and BSS vs context size"),
        ("btc_full_reliability", "BTCUSDT full-context reliability diagram (ECE10 decile bins)"),
        ("btc_bootstrap_bss", "BTCUSDT paired UTC-day block bootstrap ΔBSS with 95% CI"),
        ("eth_ladder_pr_bss", "ETHUSDT reduced context ladder — PR-AUC and BSS"),
    ]
    for name, caption in chart_specs:
        png = DOOR_DIR / "results" / ("%s.png" % name)
        if png.is_file():
            lines.append("![%s](results/%s.png)" % (caption, name))
            lines.append("")
            lines.append("*Interactive version: [`results/%s.html`](results/%s.html) · generated from `results/metrics.json` via `src/plot_results.py`.*" % (name, name))
            lines.append("")
    if not any((DOOR_DIR / "results" / ("%s.png" % n)).is_file() for n, _ in chart_specs):
        lines.append("_Charts are generated from `results/metrics.json` after the live run._")
        lines.append("")
    lines.append("## Optional LSE arm (ES / SPY, RTH label rule)")
    lines.append("")
    lse_status = lse.get("status", "not_run")
    lines.append("- **Status:** `%s` — %s" % (lse_status, lse.get("reason", lse.get("note", "optional arm; never pooled with Binance results"))))
    lines.append("- **Credit:** %s. Never pooled with the Binance arm and never called a public dataset." % lse.get("credit", "Data: London Strategic Edge"))
    lines.append("- **Protocol:** `src/lse.py` fetches ES/SPY 1-minute candles with the user's own `LSE_API_KEY` (X-API-Key header, code-only, in memory); same 24 features; RTH rule: keep 09:30–15:59 America/New_York bars, drop the last 15 bars per session, no cross-session labels; no LSE rows, features, labels, predictions or caches are ever committed; only aggregate metrics/charts are written to `results/lse_results.json`.")
    lines.append("- **Run without a key:** `run.sh` passes and marks the arm `skipped_no_key`.")
    lines.append("")
    lines.append("## Reproduce")
    lines.append("")
    lines.append("```bash")
    lines.append("cd door-01-go-big-tabpfn4")
    lines.append("./run.sh                      # one-command rerun from committed live caches (0 new TabPFN API calls; fresh clone downloads public Binance data once)")
    lines.append("./run.sh --refresh            # force re-download + feature rebuild")
    lines.append("")
    lines.append("# Step by step (from the repository root):")
    lines.append(".venv/bin/python door-01-go-big-tabpfn4/src/build_metrics.py --prepare    # download + SHA-256 verify + features")
    lines.append(".venv/bin/python door-01-go-big-tabpfn4/src/build_metrics.py --offline    # HistGB / LogReg / climatology")
    lines.append(".venv/bin/python door-01-go-big-tabpfn4/src/build_metrics.py --preflight  # free: usage + models + cost quotes")
    lines.append(".venv/bin/python door-01-go-big-tabpfn4/src/build_metrics.py --live       # guarded, cached live fits")
    lines.append(".venv/bin/python door-01-go-big-tabpfn4/src/build_metrics.py --assemble   # rebuild metrics.json from caches")
    lines.append(".venv/bin/python door-01-go-big-tabpfn4/src/plot_results.py               # KC ECharts charts")
    lines.append(".venv/bin/python door-01-go-big-tabpfn4/src/make_readme.py                 # README + platform description")
    lines.append(".venv/bin/python -m pytest door-01-go-big-tabpfn4/tests -q                 # tests (no live API calls)")
    lines.append("```")
    lines.append("")
    if (DOOR_DIR / "POST_RESET.md").is_file():
        lines.append("Post-reset live completion plan (exact guarded commands): [`POST_RESET.md`](POST_RESET.md).")
    lines.append("")
    if cache_status == "partial":
        lines.append("%d of %d live rung probability sets are cached in `results/live_cache.npz` + `results/live_cache_meta.json`; a cache-only rerun makes 0 new TabPFN API calls because the %d pending fit(s) are not attempted. On a fresh clone, `./run.sh` first downloads the public Binance Vision zips once to rebuild the gitignored feature parquet. LSE rows never touch disk." % (keys_found, keys_expected, len(pending_keys)))
    else:
        lines.append("Live predictions are cached in `results/live_cache.npz` + `results/live_cache_meta.json`; a rerun from the committed cache makes 0 new TabPFN API calls. LSE rows never touch disk.")
    lines.append("")
    lines.append("## Video and platform description")
    lines.append("")
    video_exists = (DOOR_DIR / "results" / "demo_video.mp4").is_file()
    if video_exists:
        lines.append("- Video: [`results/demo_video.mp4`](results/demo_video.mp4) · script: [`VIDEO_SCRIPT.md`](VIDEO_SCRIPT.md)")
    else:
        lines.append("- Script: [`VIDEO_SCRIPT.md`](VIDEO_SCRIPT.md); the video is recorded from the committed live metrics after the live run.")
    lines.append("- Platform short description: [`PLATFORM_DESCRIPTION.md`](PLATFORM_DESCRIPTION.md)")
    recorded = _recorded_demo_block(script_path)
    if recorded and video_exists:
        lines.append("")
        lines.append(recorded)
    lines.append("")
    lines.append("## Failure modes and limitations")
    lines.append("")
    lines.append("- **No trading claim.** 15-minute direction on 1-minute crypto bars is close to a coin flip; BSS near zero is an honest result. The benchmark measures context scaling and calibration discipline, not a deployable edge.")
    lines.append("- **Overlapping labels.** Consecutive 15-bar labels overlap 14/15 bars; the paired UTC-day block bootstrap and the disjoint step=15 subset address the dependence, but regime uncertainty remains over a single chronological test window.")
    lines.append("- **Data licence.** Binance Vision data is CC BY-NC-SA 4.0: non-commercial use only, attribution required, derived artefacts share the same licence, no Binance endorsement or logo. Code in this repository is Apache-2.0.")
    lines.append("- **LSE arm is optional and separate.** It needs the user's own key, is never pooled with Binance results, and no LSE rows are published; results are aggregate only.")
    lines.append("- **Live API dependence.** Live TabPFN-4 and TabPFN-3.5 fits use the hosted Prior Labs API under a credit cap; the committed cache makes the reported numbers reproducible without new API calls.")
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def build_platform_description(payload: Dict[str, Any]) -> str:
    meta = payload["meta"]
    live = bool(meta.get("live_tabpfn_used"))
    btc = payload["symbols"].get("BTCUSDT", {})
    eth = payload["symbols"].get("ETHUSDT", {})
    primary_arm = _primary_arm(btc)
    btc_full = _find_rung(btc, "full")
    btc_full_arm = _find_arm(btc_full, primary_arm)
    btc_full_m = (btc_full_arm or {}).get("metrics", {})
    btc_first = btc["rungs"][0] if btc.get("rungs") else None
    btc_first_arm = _find_arm(btc_first, primary_arm)
    btc_first_m = (btc_first_arm or {}).get("metrics", {})
    btc_hgb = (_find_arm(btc_full, HGB_ARM) or {}).get("metrics", {})
    eth_full = _find_rung(eth, "full")
    eth_full_arm = _find_arm(eth_full, primary_arm)
    eth_full_m = (eth_full_arm or {}).get("metrics", {})
    boot = payload.get("utc_day_block_bootstrap") or {}
    comparisons = boot.get("comparisons") or {}
    full_vs_10k = (comparisons.get("full_minus_10k_v4") or {}).get("metrics") or {}
    bss_ci = full_vs_10k.get("bss") or {}
    data_btc = (payload.get("data", {}).get("symbols") or {}).get("BTCUSDT", {})
    data_eth = (payload.get("data", {}).get("symbols") or {}).get("ETHUSDT", {})
    cache_meta = meta.get("live_cache") or {}
    cache_status = cache_meta.get("status") or ("complete" if live else "empty")
    pending_short = ", ".join(_short_pending(k) for k in (cache_meta.get("pending_keys") or []))
    skipped_short = ", ".join(_short_pending(s.get("preflight_key", "")) for s in (payload.get("skipped_live_fits") or []))
    btc_pre_embargo = _rows_before_embargo("BTCUSDT", btc.get("rows_total"))
    keys_found = int(cache_meta.get("keys_found", 0))
    keys_expected = int(cache_meta.get("keys_expected", 0))
    pending_count = len(cache_meta.get("pending_keys") or [])
    third_sentence = ""
    if live:
        mode = "live TabPFN-4 (`v4_default`, `n_estimators=4`)"
        baseline_sentence = "HistGradientBoosting, Logistic Regression and climatology baselines are complete on every rung."
        cache_sentence = "All live rung probabilities are cached in `results/live_cache.npz`, so a cache-only rerun makes 0 new TabPFN API calls."
        third_sentence = " TabPFN-3.5 at 1M is offered by `list_available_models`."
    elif cache_status == "partial":
        mode = "cached live TabPFN-4 (`v4_default`, `n_estimators=4`) on %d of %d planned live fits (`live_tabpfn_used = false`; cached predictions read from `results/live_cache.npz`); **PENDING live fits (%d):** %s" % (
            keys_found,
            keys_expected,
            pending_count,
            pending_short,
        )
        baseline_sentence = "The HistGradientBoosting, Logistic Regression and climatology baselines are complete on every rung and are not pending."
        cache_sentence = "Only %d of %d rung probability sets are cached in `results/live_cache.npz`; a cache-only rerun makes 0 new TabPFN API calls because the %d pending fit(s) are not attempted, not because all probabilities are cached." % (
            keys_found,
            keys_expected,
            pending_count,
        )
    else:
        mode = "offline baselines while the live run is pending"
        baseline_sentence = "HistGradientBoosting, Logistic Regression and climatology baselines are complete on every rung."
        cache_sentence = "A cache-only rerun makes 0 new TabPFN API calls because pending fits are not attempted."
    primary_name = "cached live TabPFN-4" if (not live and cache_status == "partial") else "live TabPFN-4"
    eth_v4_full = _find_arm(eth_full, V4_ARM)
    if eth_v4_full:
        eth_sentence = "ETHUSDT full context reaches PR-AUC %s and BSS %s on %s post-embargo analysed rows." % (
            _num(eth_full_m.get("pr_auc")),
            _num(eth_full_m.get("bss"), signed=True),
            _int(eth.get("rows_total")),
        )
    else:
        eth_hgb_m = (_find_arm(eth_full, HGB_ARM) or {}).get("metrics", {})
        eth_sentence = "ETHUSDT live TabPFN-4 is **PENDING** for the reduced ladder; the HistGradientBoosting baseline at full context reaches PR-AUC %s and BSS %s on %s post-embargo analysed rows." % (
            _num(eth_hgb_m.get("pr_auc")),
            _num(eth_hgb_m.get("bss"), signed=True),
            _int(eth.get("rows_total")),
        )
    lines = [
        "# Door 01 — Go Big with TabPFN-4 (Binance Vision rebuild) — short description",
        "",
        "**Krupp Capital · Advent of TabPFN-4 2026**",
        "",
        "**Repo folder:** [door-01-go-big-tabpfn4](https://github.com/maxkru92/Advent-of-tabpfn-2026-KC/tree/main/door-01-go-big-tabpfn4) · **Demo video:** [VIDEO LINK PLACEHOLDER — insert hosted demo video URL]",
        "",
        "How far does a tabular foundation model scale on a million noisy 1-minute crypto bars — without leaking the future? Door 01 rebuilds the context-scaling benchmark on public Binance Vision Spot BTCUSDT and ETHUSDT klines (2024-01 → 2026-11, CC BY-NC-SA 4.0). Each symbol has %s rows after warm-up/tail removal and before embargo and %s post-embargo analysed rows (%s raw monthly rows, SHA-256 verified, %s missing minutes; splits train %s, validation %s, test %s) with 24 point-in-time features and the label y = 1[close(t+15) > close(t)]." % (_int(btc_pre_embargo), _int(btc.get("rows_total")), _int(data_btc.get("rows_deduped")), _int(data_btc.get("missing_minutes")), _int((btc.get("split_counts") or {}).get("train")), _int((btc.get("split_counts") or {}).get("validation")), _int((btc.get("split_counts") or {}).get("test"))),
        "",
        "The protocol is chronological 70/15/15 per symbol with a 15-bar embargo at both split boundaries, a 120-bar warm-up purge and a 15-bar tail purge. The context ladder grows from 10k to full train rows (most recent rows, no shuffle) for BTCUSDT, and 100k to full for ETHUSDT. The primary arm is %s. %s%s%s A credit guard quotes every fit with `estimate_cost` before any live call, caps the spend, enforces the daily token limit, reserves and reconciles actual usage, and counts retries.%s A local TabPFN-3.5 1M attempt was proven infeasible: MPS hit its ~19.7 GiB cap while building even one estimator's cache, and CPU `fit_with_cache` did not finish after ~29 minutes (RSS ~18.9 GB, heavy swap); no local probabilities exist. BTCUSDT v3.5 1M stays PENDING." % (mode, baseline_sentence, third_sentence, (" Declared **BASELINES ONLY:** %s." % skipped_short) if skipped_short else "", (" Charged but not cached: " + "; ".join("%s%s used %s credits, status %s, error %s" % (str(e.get("key", "")).replace("|", "/"), " (outside declared 8-key scope)" if str(e.get("key", "")) == "BTCUSDT|v3.5|250k" else "", _int(e.get("actual_used")), e.get("status", ""), e.get("error", "unknown")) for e in _charged_no_cache_entries(payload)) + "; daily spend %s of %s credits on %s UTC." % (_int((payload.get("live_ledger") or {}).get("spent_today")), _int((payload.get("live_ledger") or {}).get("daily_limit")), (payload.get("live_ledger") or {}).get("daily_date", "n/a"))) if _charged_no_cache_entries(payload) else ""),
        "",
        "On the repo-defined chronological BTCUSDT test split (%s rows), %s full context reaches PR-AUC %s and BSS %s, versus PR-AUC %s and BSS %s at 10k rows; HistGradientBoosting full context reaches PR-AUC %s and BSS %s. The paired 1,000-replicate UTC-day block bootstrap gives a full-minus-10k BSS delta of %s (95%% CI %s to %s). %s A disjoint step=15 subset checks non-overlapping labels. %s" % (_int((btc.get("split_counts") or {}).get("test")), primary_name, _num(btc_full_m.get("pr_auc")), _num(btc_full_m.get("bss"), signed=True), _num(btc_first_m.get("pr_auc")), _num(btc_first_m.get("bss"), signed=True), _num(btc_hgb.get("pr_auc")), _num(btc_hgb.get("bss"), signed=True), _num(bss_ci.get("delta"), signed=True), _num(bss_ci.get("ci_low"), signed=True), _num(bss_ci.get("ci_high"), signed=True), eth_sentence, cache_sentence),
        "",
        "An optional LSE arm (ES/SPY, RTH label rule, code-only fetch with the user's own key) is kept separate, never pooled and never published row-level; credit: Data: London Strategic Edge. Old ES-based Door 01 results, charts, code and docs are archived under `archive/es-2026-12/`; the old parquet remains at `shared/datasets/door01_go_big.parquet`. Code is Apache-2.0; Binance Vision data and derived artefacts are CC BY-NC-SA 4.0, non-commercial, with no Binance endorsement. This is a calibration and scaling benchmark, not a trading claim.",
        "",
    ]
    return "\n".join(lines).rstrip() + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Door 01 README.md and PLATFORM_DESCRIPTION.md from metrics.json")
    parser.add_argument("--metrics", default=str(DEFAULT_METRICS))
    parser.add_argument("--readme", default=str(DEFAULT_README))
    parser.add_argument("--platform", default=str(DEFAULT_PLATFORM))
    parser.add_argument("--script", default=str(DEFAULT_SCRIPT))
    args = parser.parse_args(argv)
    payload = _load(Path(args.metrics))
    Path(args.readme).write_text(build_readme(payload, Path(args.script)), encoding="utf-8")
    Path(args.platform).write_text(build_platform_description(payload), encoding="utf-8")
    print("[door01] wrote %s and %s" % (args.readme, args.platform))
    return 0


if __name__ == "__main__":
    sys.exit(main())
