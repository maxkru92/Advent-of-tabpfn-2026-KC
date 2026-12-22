#!/usr/bin/env python3
"""Record the Door 01 rebuild demo video (~3 min) from results/metrics.json.

Narration and deck numbers are generated from ``results/metrics.json`` so the
video, ``VIDEO_SCRIPT.md``, ``README.md`` and ``PLATFORM_DESCRIPTION.md`` stay
in sync. The deck uses the shared KC Terminal scene kit, embeds the committed
KC ECharts PNGs and is voiced with the shared local Kokoro TTS. No API calls
are made during recording.

By default the recorder fails closed unless ``live_tabpfn_used`` is true.
``--allow-partial`` records an explicitly labelled interim cut from the cached
live rungs with PENDING markers (used before the post-reset live fits run).

Usage (from the repository root):
    .venv/bin/python door-01-go-big-tabpfn4/src/record_demo_video.py
    .venv/bin/python door-01-go-big-tabpfn4/src/record_demo_video.py --allow-partial
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent
for _path in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from shared import demo_video, tts_voice  # noqa: E402
import make_readme  # noqa: E402

DEFAULT_OUT = DOOR_DIR / "results" / "demo_video.mp4"
DEFAULT_SCRIPT = DOOR_DIR / "VIDEO_SCRIPT.md"
DEFAULT_METRICS = DOOR_DIR / "results" / "metrics.json"
DEFAULT_RESULTS = DOOR_DIR / "results"
MAX_DURATION_SECONDS = min(demo_video.MAX_DURATION_SECONDS, 180.0)
SCENE_LABELS = (
    "title",
    "dataset",
    "method & credit guard",
    "BTC ladder chart",
    "calibration reliability",
    "bootstrap & ETH & LSE",
    "takeaway",
)
HEX_EXPECTED_TERMS = ("TabPFN", "BSS", "Binance", "bootstrap", "London Strategic Edge")


def _num(value: Optional[float], signed: bool = False) -> str:
    if value is None:
        return "n/a"
    return (("%+." if signed else "%.") + "4f") % float(value)


def _int(value: Any) -> str:
    try:
        return format(int(value), ",")
    except (TypeError, ValueError):
        return "n/a"


def _find_rung(symbol_block: Dict[str, Any], label: str) -> Dict[str, Any]:
    for rung in symbol_block["rungs"]:
        if rung["context"]["label"] == label:
            return rung
    raise KeyError("rung %r not found" % label)


def _arm_metrics(symbol_block: Dict[str, Any], label: str, arm_id: str) -> Optional[Dict[str, Any]]:
    arm = _find_rung(symbol_block, label)["arms"].get(arm_id)
    return None if arm is None else arm["metrics"]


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
        return "%s %s v3.5" % (short, label)
    return "%s %s" % (short, label)


def _scope_text(payload: Dict[str, Any]) -> Dict[str, Any]:
    meta = payload["meta"]
    cache = meta.get("live_cache") or {}
    status = cache.get("status") or ("complete" if meta.get("live_tabpfn_used") else "empty")
    pending = [_short_pending(k) for k in (cache.get("pending_keys") or [])]
    skipped = [_short_pending(s.get("preflight_key", "")) for s in (payload.get("skipped_live_fits") or [])]
    if meta.get("live_tabpfn_used"):
        pill = "● LIVE TABPFN-4"
        if skipped:
            pill = "● LIVE TABPFN-4 · DECLARED SCOPE"
        live_text = '● LIVE TABPFN-4 · live_tabpfn_used: true · model_path="v4_default"'
    else:
        pill = "● LIVE CACHE %d/%d · PENDING" % (int(cache.get("keys_found", 0)), int(cache.get("keys_expected", 0)))
        live_text = "● LIVE CACHE %d/%d · PENDING: %s" % (
            int(cache.get("keys_found", 0)),
            int(cache.get("keys_expected", 0)),
            ", ".join(pending) or "none",
        )
        if skipped:
            live_text += " · BASELINES ONLY: " + ", ".join(skipped)
    return {
        "status": status,
        "found": int(cache.get("keys_found", 0)),
        "expected": int(cache.get("keys_expected", 0)),
        "pending": pending,
        "skipped": skipped,
        "pill": pill,
        "live_text": live_text,
        "complete": bool(meta.get("live_tabpfn_used")),
    }


def verify_metrics(payload: Dict[str, Any], allow_partial: bool = False) -> None:
    meta = payload.get("meta") or {}
    cache = meta.get("live_cache") or {}
    complete = bool(meta.get("live_tabpfn_used"))
    partial_ok = allow_partial and cache.get("status") == "partial" and int(cache.get("keys_found", 0)) > 0
    if not complete and not partial_ok:
        raise RuntimeError(
            "Video requires complete live metrics (live_tabpfn_used=true) unless --allow-partial is set "
            "with a non-empty partial live cache."
        )
    btc = payload["symbols"].get("BTCUSDT", {})
    if _arm_metrics(btc, "full", "tabpfn4_v4") is None or _arm_metrics(btc, "10k", "tabpfn4_v4") is None:
        raise RuntimeError("BTCUSDT live TabPFN-4 full and 10k rungs are required for the video")
    boot = payload.get("utc_day_block_bootstrap") or {}
    if not boot.get("comparisons"):
        raise RuntimeError("UTC-day block bootstrap missing in metrics.json")
    for name in ("btc_ladder_pr_bss.png", "btc_full_reliability.png", "btc_bootstrap_bss.png"):
        if not (DEFAULT_RESULTS / name).is_file():
            raise RuntimeError("missing chart %s; run plot_results.py first" % name)


def build_scenes(payload: Dict[str, Any]) -> List[Dict[str, str]]:
    meta = payload["meta"]
    btc = payload["symbols"]["BTCUSDT"]
    eth = payload["symbols"]["ETHUSDT"]
    data = payload.get("data") or {}
    data_btc = (data.get("symbols") or {}).get("BTCUSDT", {})
    preflight = payload.get("preflight") or {}
    usage = preflight.get("usage") or {}
    scope = _scope_text(payload)
    v4_full = _arm_metrics(btc, "full", "tabpfn4_v4") or {}
    v4_first = _arm_metrics(btc, "10k", "tabpfn4_v4") or {}
    hgb_full = _arm_metrics(btc, "full", "hist_gradient_boosting") or {}
    lr_full = _arm_metrics(btc, "full", "logistic_regression") or {}
    eth_full_v4 = _arm_metrics(eth, "full", "tabpfn4_v4")
    eth_full_hgb = _arm_metrics(eth, "full", "hist_gradient_boosting") or {}
    eth_full = eth_full_v4 if eth_full_v4 is not None else eth_full_hgb
    eth_skipped = any("ETH" in s and "full" in s for s in scope["skipped"])
    eth_pending = eth_full_v4 is None and not eth_skipped
    boot = payload["utc_day_block_bootstrap"]
    comp = (boot.get("comparisons") or {}).get("full_minus_10k_v4", {}).get("metrics", {}).get("bss", {})
    disjoint_rows = (payload.get("disjoint_step15") or {}).get("BTCUSDT", {}).get("n_rows")
    rel_arms = (payload.get("reliability_primary_full") or {}).get("arms") or {}
    hw = meta.get("hardware") or {}
    cache_note = ""
    live_word = "live" if scope["complete"] else "cached live"
    if scope["pending"]:
        pending_count = len(scope["pending"])
        cache_note = " %d %s PENDING: %s." % (
            pending_count,
            "fit stays" if pending_count == 1 else "fits stay",
            ", ".join(scope["pending"]),
        )
    if scope["skipped"]:
        cache_note += " Declared baselines-only: %s." % ", ".join(scope["skipped"])
    if eth_pending:
        eth_sentence = (
            "Ethereum %s TabPFN-4 is pending; HistGradientBoosting reaches PR-AUC %s and BSS %s on %s rows."
            % (live_word, _num(eth_full.get("pr_auc")), _num(eth_full.get("bss"), signed=True), _int(eth.get("rows_total")))
        )
    elif eth_full_v4 is None:
        eth_sentence = (
            "Ethereum is declared baselines-only; the HistGradientBoosting baseline reaches PR-AUC %s and BSS %s on %s rows."
            % (_num(eth_full.get("pr_auc")), _num(eth_full.get("bss"), signed=True), _int(eth.get("rows_total")))
        )
    else:
        eth_sentence = "Ethereum %s TabPFN-4 reaches PR-AUC %s and BSS %s on %s cleaned rows." % (
            live_word,
            _num(eth_full_v4.get("pr_auc")),
            _num(eth_full_v4.get("bss"), signed=True),
            _int(eth.get("rows_total")),
        )
    scenes = [
        {
            "label": "title",
            "visual": "Title card: Door 01 — Go Big with TabPFN-4 · Binance Vision rebuild · cached live TabPFN-4 (interim) or live TabPFN-4",
            "narration": (
                "Door 01: Go Big with TabPFN-4 on Binance Vision one-minute bars. "
                "Can it scale without leaking the future?"
            ),
        },
        {
            "label": "dataset",
            "visual": (
                "Dataset card: Binance Vision Spot BTCUSDT + ETHUSDT 1m klines, 35 monthly zips per symbol, "
                "SHA-256 verified, microsecond timestamps handled, 24 PIT features, chronological 70/15/15 + embargo"
            ),
            "narration": (
                "Binance Vision Spot klines for BTCUSDT and ETHUSDT, twenty twenty-four to twenty twenty-six: "
                "thirty-five monthly zips per symbol, SHA-256 verified. Each symbol gives %s analysed one-minute "
                "rows. Twenty-four point-in-time features cover returns, volatility, range, volume and taker flow. "
                "The label is one if the close fifteen bars ahead is higher. Chronological split seventy, fifteen, "
                "fifteen; fifteen-bar embargo at both boundaries. Binance data is CC BY-NC-SA four point zero, "
                "non-commercial, no endorsement."
                % _int(btc.get("rows_total"))
            ),
        },
        {
            "label": "method & credit guard",
            "visual": (
                "Method card: context ladder 10k..full BTC and 100k..full ETH; %s TabPFN-4 v4_default n_estimators=4; "
                "TabPFN-3.5 at 1M if offered (local 1M attempt infeasible: MPS OOM at ~19.7 GiB cap, CPU unfinished after ~29 min; "
                "API v3.5 250k salvage charged without cache, HTTP 429 on retry; excluded from results); "
                "HistGB / LogReg / climatology baselines complete; preflight quotes, balance, cap, daily limit, retries; pending list" % live_word
            ),
            "narration": (
                "Bitcoin runs from ten thousand to full context; Ethereum from one hundred thousand to full; "
                "the most recent rows, no shuffle. Primary arm: %s TabPFN-4, vee four default, four estimators; "
                "HistGradientBoosting, Logistic Regression and climatology are complete baselines. The credit "
                "guard quotes, caps at %s, enforces a %s daily limit, reserves, reconciles and aborts "
                "loudly. Local vee three point five one-M was infeasible and a two-fifty-K A-P-I salvage "
                "was charged without a cache; neither enters the results.%s"
                % (
                    live_word,
                    _int(preflight.get("safe_cap")),
                    _int(preflight.get("daily_limit")),
                    cache_note,
                )
            ),
        },
        {
            "label": "BTC ladder chart",
            "visual": "Chart results/btc_ladder_pr_bss.png (cyan %s TabPFN-4 PR-AUC and dashed BSS, red HistGB, blue LogReg) + side card: accuracy, fit/predict runtime, credits, hardware" % live_word,
            "narration": (
                "On the Bitcoin test split of %s rows, %s TabPFN-4 full context reaches accuracy %s, PR-AUC %s "
                "and BSS %s, against PR-AUC %s and BSS %s at ten thousand. Runtime, credits and hardware are on screen."
                % (
                    _int(btc["split_counts"]["test"]),
                    live_word,
                    _num(v4_full.get("accuracy")),
                    _num(v4_full.get("pr_auc")),
                    _num(v4_full.get("bss"), signed=True),
                    _num(v4_first.get("pr_auc")),
                    _num(v4_first.get("bss"), signed=True),
                )
            ),
        },
        {
            "label": "calibration reliability",
            "visual": "Chart results/btc_full_reliability.png (ECE10 decile reliability bins, full-context arms)",
            "narration": (
                "At full context, TabPFN-4 ECE is %s; HistGradientBoosting %s; Logistic Regression %s. "
                "Brier and BSS decide, so ranking without calibration does not win."
                % (
                    _num((rel_arms.get("tabpfn4_v4") or {}).get("ece")),
                    _num((rel_arms.get("hist_gradient_boosting") or {}).get("ece")),
                    _num((rel_arms.get("logistic_regression") or {}).get("ece")),
                )
            ),
        },
        {
            "label": "bootstrap & ETH & LSE",
            "visual": "Charts results/btc_bootstrap_bss.png and results/eth_ladder_pr_bss.png + LSE optional note",
            "narration": (
                "A thousand-replicate UTC-day bootstrap over %s days gives a full-minus-ten-thousand BSS "
                "delta of %s, interval %s to %s. %s The optional LSE arm stays separate, never pooled, "
                "credited to London Strategic Edge."
                % (
                    _int(boot.get("n_blocks")),
                    _num(comp.get("delta"), signed=True),
                    _num(comp.get("ci_low"), signed=True),
                    _num(comp.get("ci_high"), signed=True),
                    eth_sentence,
                )
            ),
        },
        {
            "label": "takeaway",
            "visual": "Takeaway card + repository URL + OK — 0 findings + archived ES result note",
            "narration": (
                "Takeaway: scale context with point-in-time discipline, report calibration next to ranking, and "
                "treat near-zero skill honestly. Cached rerun makes zero new API calls. Code Apache two; data "
                "CC BY-NC-SA four. Not a trading claim."
            ),
        },
    ]
    return scenes


def build_deck_html(payload: Dict[str, Any], results_dir: Path) -> str:
    meta = payload["meta"]
    btc = payload["symbols"]["BTCUSDT"]
    eth = payload["symbols"]["ETHUSDT"]
    data = payload.get("data") or {}
    data_btc = (data.get("symbols") or {}).get("BTCUSDT", {})
    preflight = payload.get("preflight") or {}
    ledger = payload.get("live_ledger") or {}
    charged = [
        e
        for e in (ledger.get("entries") or [])
        if str(e.get("status") or "") not in ("ok", "failed") and int(e.get("actual_used") or 0) > 0
    ]
    scope = _scope_text(payload)
    live_text = scope["live_text"]
    live_label = "live TabPFN-4" if scope["complete"] else "cached live TabPFN-4"
    live_label_title = "Live TabPFN-4" if scope["complete"] else "Cached live TabPFN-4"
    v4_full_arm = _find_rung(btc, "full")["arms"].get("tabpfn4_v4") or {}
    v4_full = v4_full_arm.get("metrics") or {}
    v4_first = _arm_metrics(btc, "10k", "tabpfn4_v4") or {}
    v4_runtime = v4_full_arm.get("runtime") or {}
    v4_credits = v4_full_arm.get("credits") or {}
    hw = meta.get("hardware") or {}
    hgb_full = _arm_metrics(btc, "full", "hist_gradient_boosting") or {}
    lr_full = _arm_metrics(btc, "full", "logistic_regression") or {}
    eth_full_v4 = _arm_metrics(eth, "full", "tabpfn4_v4")
    eth_full_hgb = _arm_metrics(eth, "full", "hist_gradient_boosting") or {}
    eth_full = eth_full_v4 if eth_full_v4 is not None else eth_full_hgb
    eth_skipped = any("ETH" in s and "full" in s for s in scope["skipped"])
    eth_pending = eth_full_v4 is None and not eth_skipped
    rel_arms = (payload.get("reliability_primary_full") or {}).get("arms") or {}
    boot = payload["utc_day_block_bootstrap"]
    comp = (boot.get("comparisons") or {}).get("full_minus_10k_v4", {}).get("metrics", {}).get("bss", {})
    total = len(SCENE_LABELS)
    chart_ladder = demo_video.data_uri_png(results_dir / "btc_ladder_pr_bss.png")
    chart_rel = demo_video.data_uri_png(results_dir / "btc_full_reliability.png")
    chart_boot = demo_video.data_uri_png(results_dir / "btc_bootstrap_bss.png")
    eth_png = results_dir / "eth_ladder_pr_bss.png"
    chart_eth = demo_video.data_uri_png(eth_png) if eth_png.is_file() else None
    pending_pill_text = scope["pill"]

    # Scene 1 — title
    title_body = (
        '<div class="hero"><div>'
        '<div class="hero-kicker">'
        + demo_video.pill(pending_pill_text)
        + demo_video.pill("BINANCE VISION · CC BY-NC-SA 4.0", "gold")
        + demo_video.pill("24 PIT FEATURES")
        + "</div>"
        "<h1>Door 01 —<br><span class=\"accent\">Go Big</span><br>with TabPFN-4</h1>"
        '<div class="subtitle">A context-scaling and calibration benchmark on <strong>1.5 million</strong> one-minute '
        "crypto bars per symbol — with point-in-time discipline and a hard credit guard.</div>"
        '<div class="hero-stats">'
        '<div class="stat"><div class="value">%s</div><div class="label">BTCUSDT cleaned rows</div></div>'
        '<div class="stat"><div class="value">%s</div><div class="label">ETHUSDT cleaned rows</div></div>'
        '<div class="stat"><div class="value">%s</div><div class="label">SHA-256 verified monthly zips</div></div>'
        '<div class="stat"><div class="value">%s</div><div class="label">Features · point-in-time</div></div>'
        "</div></div>"
        '<div class="hero-side card"><div class="head">Run snapshot</div>'
        '<div class="row"><span>Primary arm</span><b>TabPFN-4 v4_default</b></div>'
        '<div class="row"><span>Estimators</span><b>4</b></div>'
        '<div class="row"><span>Live cache</span><b>%d / %d keys</b></div>'
        '<div class="row"><span>Test split</span><b>%s rows</b></div>'
        '<div class="row"><span>Rerun API calls</span><b>0 (cached)</b></div>'
        '<div class="note" style="margin-top:10px;padding:10px 12px">'
        + (
            "PENDING: %s." % ", ".join(scope["pending"]) if scope["pending"] else "Live scope complete."
        )
        + (
            " <b>BASELINES ONLY:</b> %s." % ", ".join(scope["skipped"]) if scope["skipped"] else ""
        )
        + "</div></div></div>"
    ) % (
            _int(btc.get("rows_total")),
            _int(eth.get("rows_total")),
            _int(data_btc.get("sha256_verified_months")),
            int(meta.get("feature_count", 24)),
            scope["found"],
            scope["expected"],
            _int(btc["split_counts"]["test"]),
        )
    s1 = demo_video.scene_section(1, total, right="Door 01 · Deadline 2026-12-22", heading="Door 01", subheading="", body_html=title_body, show_title=False, footer_center="BINANCE VISION SPOT BTCUSDT + ETHUSDT · 1M KLINES", live_text=live_text)

    # Scene 2 — dataset
    s2_body = (
        demo_video.metric_cards(
            [
                (_int(btc.get("rows_total")), "BTCUSDT cleaned 1-minute rows"),
                (_int(data_btc.get("sha256_verified_months")), "SHA-256 verified monthly zips per symbol"),
                (_int(data_btc.get("us_months")), "Months in microsecond timestamp format"),
                (_int(data_btc.get("missing_minutes")), "Missing minutes reported by gap scan"),
            ]
        )
        + "<div style=\"height:18px\"></div>"
        + demo_video.info_cards(
            [
                ("Source · licence", "Binance Vision Spot", "data.binance.vision monthly klines, 2024-01 → 2026-11. CC BY-NC-SA 4.0, non-commercial, no endorsement or logo."),
                ("Features · 24 PIT", "No RSI, no SMA", "ret/rv/range windows, close_loc, log volume/quote/trades, volume_z_60, taker ratios and imbalance, tod/dow sin/cos."),
                ("Splits · embargo", "70 / 15 / 15", "Chronological per symbol; 15-bar embargo at both boundaries; 120-bar warm-up purge; 15-bar tail purge."),
            ],
            accents=("gold", "cyan", "green"),
        )
        + '<div class="note card"><strong>Target:</strong> y = 1[close(t+15) &gt; close(t)] on the continuous 1-minute grid; '
        "labels with an incomplete or gapped 15-bar forward window are purged. Dedupe: %s rows; 2025+ microsecond timestamps converted to milliseconds.</div>"
        % _int(data_btc.get("duplicates_removed"))
    )
    s2 = demo_video.scene_section(2, total, right="Door 01 · Dataset", heading="Dataset · Binance Vision 1m klines", subheading="BTCUSDT + ETHUSDT · 35 monthly zips each · SHA-256 verified · CC BY-NC-SA 4.0", body_html=s2_body, pill_html=demo_video.pill("● PUBLIC DATA · ATTRIBUTION REQUIRED", "gold"), footer_center="BINANCE VISION SPOT · 2024-01 → 2026-11 · NON-COMMERCIAL", live_text=live_text)

    # Scene 3 — method + credit guard
    s3_body = (
        demo_video.info_cards(
            [
                ("Context ladder", "10k → full", "BTCUSDT ladder 10k / 50k / 100k / 250k / 500k / 1M / full; ETHUSDT 100k / 1M / full. Most recent train rows, chronological, no shuffle."),
                ("Arms", "TabPFN-4 v4_default", "Primary arm: %s, n_estimators=4; TabPFN-3.5 v3.5_default at 1M when offered; baselines HistGradientBoosting, Logistic Regression, climatology." % live_label),
                ("Credit guard", "Preflight → reserve → reconcile", "get_api_usage + list_available_models + estimate_cost before any fit; cap %s, safe cap %s, available %s, daily limit %s; retries counted." % (_int(preflight.get("cap")), _int(preflight.get("safe_cap")), _int(preflight.get("available_to_spend")), _int(preflight.get("daily_limit")))),
            ],
            accents=("cyan", "green", "gold"),
        )
        + '<div class="note card" style="margin-top:18px"><strong>Guard behaviour:</strong> abort loudly when a full-context quote or remaining plan '
        "exceeds the cap/available balance, or when a quote exceeds the daily budget; never silently truncate rows or change n_estimators. "
        "Ledger: spent %s credits, spent today %s of %s (%s UTC), reserved %s; preflight remaining-plan quote was %s.</div>"
        % (
            _int(ledger.get("spent", 0)),
            _int(ledger.get("spent_today", 0)),
            _int(ledger.get("daily_limit", 0)),
            ledger.get("daily_date", "n/a"),
            _int(ledger.get("reserved", 0)),
            _int(preflight.get("remaining_plan_quoted")),
        )
        + (
            '<div class="note card" style="margin-top:12px"><strong>Charged but not cached:</strong> %s. '
            "Local TabPFN-3.5 1M attempt infeasible: MPS OOM at the ~19.7 GiB cap; CPU fit_with_cache unfinished after ~29 min; "
            "no local probabilities. The 250k salvage is outside the declared 8-key scope and excluded from all metrics; "
            "BTC 1M v3.5 stays PENDING.</div>"
            % "; ".join(
                "%s (%s credits, %s)"
                % (str(e.get("key", "")).replace("|", "/"), _int(e.get("actual_used")), e.get("error", "unknown"))
                for e in charged
            )
            if charged
            else ""
        )
    )
    s3 = demo_video.scene_section(3, total, right="Door 01 · Method & credit guard", heading="Method · context ladder + credit guard", subheading="Hosted TabPFN-4 / TabPFN-3.5 · baselines on every rung · capped credits", body_html=s3_body, pill_html=demo_video.pill(pending_pill_text), footer_center="PREFLIGHT QUOTED · RESERVED · RECONCILED · RETRIES COUNTED", live_text=live_text)

    # Scene 4 — BTC ladder chart
    s4_body = (
        '<div class="chart-grid">'
        '<img class="chart-img" src="%s" alt="BTCUSDT context ladder">' % chart_ladder
        + '<div class="side">'
        '<div class="side-card card cyan"><div class="label">BTCUSDT · full context · %s</div>'
        '<div class="row"><span>Accuracy</span><b>%s</b></div>'
        '<div class="row"><span>ROC-AUC</span><b>%s</b></div>'
        '<div class="row"><span>PR-AUC</span><b>%s</b></div>'
        '<div class="row"><span>Brier</span><b>%s</b></div>'
        '<div class="row"><span>BSS</span><b>%s</b></div>'
        '<div class="row"><span>Log-Loss</span><b>%s</b></div>'
        '<div class="row"><span>ECE10</span><b>%s</b></div>'
        '<div class="row"><span>Fit / Predict s</span><b>%s / %s</b></div>'
        '<div class="row"><span>Credits est / actual</span><b>%s / %s</b></div>'
        '<div class="row"><span>Hardware</span><b>%s · %s cores · %s GB</b></div>'
        '<div class="delta">vs 10k: PR-AUC %s · BSS %s</div></div>'
        '<div class="side-card card red"><div class="label">Baselines · full context</div>'
        '<div class="row"><span>HistGB PR-AUC / BSS</span><b>%s / %s</b></div>'
        '<div class="row"><span>LogReg PR-AUC / BSS</span><b>%s / %s</b></div></div>'
        "</div></div>"
        % (
            live_label,
            _num(v4_full.get("accuracy")),
            _num(v4_full.get("roc_auc")),
            _num(v4_full.get("pr_auc")),
            _num(v4_full.get("brier")),
            _num(v4_full.get("bss"), signed=True),
            _num(v4_full.get("log_loss")),
            _num(v4_full.get("ece")),
            _num(v4_runtime.get("fit_seconds")),
            _num(v4_runtime.get("predict_seconds")),
            _int(v4_credits.get("estimated")),
            _int(v4_credits.get("actual")),
            hw.get("cpu_brand", hw.get("processor", "unknown")),
            hw.get("cpu_count", "?"),
            hw.get("ram_gb", "?"),
            _num(v4_first.get("pr_auc")),
            _num(v4_first.get("bss"), signed=True),
            _num(hgb_full.get("pr_auc")),
            _num(hgb_full.get("bss"), signed=True),
            _num(lr_full.get("pr_auc")),
            _num(lr_full.get("bss"), signed=True),
        )
    )
    s4 = demo_video.scene_section(4, total, right="Door 01 · BTCUSDT ladder", heading="Results · BTCUSDT context ladder",         subheading="Repo-defined chronological test split · %s rows · %s vs baselines" % (_int(btc["split_counts"]["test"]), live_label), body_html=s4_body, pill_html=demo_video.pill(pending_pill_text if not scope["complete"] else "● LIVE TABPFN-4"), footer_center="PR-AUC · BSS · ECE10 · CHRONOLOGICAL TEST SPLIT", live_text=live_text)

    # Scene 5 — reliability
    rel_cards = []
    for arm_id, label in (("tabpfn4_v4", "TabPFN-4"), ("hist_gradient_boosting", "HistGB"), ("logistic_regression", "LogReg")):
        arm_rel = rel_arms.get(arm_id) or {}
        if arm_rel:
            rel_cards.append('<div class="side-card card"><div class="label">%s · full</div><div class="row"><span>ECE10</span><b>%s</b></div><div class="row"><span>Brier</span><b>%s</b></div><div class="row"><span>BSS</span><b>%s</b></div></div>' % (label, _num(arm_rel.get("ece")), _num(arm_rel.get("brier")), _num(arm_rel.get("bss"), signed=True)))
    s5_body = ('<div class="chart-grid"><img class="chart-img" src="%s" alt="Full-context reliability"><div class="side">%s</div></div>' % (chart_rel, "".join(rel_cards)))
    s5 = demo_video.scene_section(5, total, right="Door 01 · Calibration", heading="Calibration · full-context reliability", subheading="ECE10 decile reliability bins · predicted probability vs observed frequency", body_html=s5_body, pill_html=demo_video.pill("● CALIBRATION FIRST"), footer_center="BRIER · BSS · ECE10 · PROPER SCORING RULES", live_text=live_text)

    # Scene 6 — bootstrap + ETH + LSE
    if eth_full_v4 is not None:
        eth_label = "ETHUSDT · reduced ladder · full context · %s" % live_label
        eth_card_accent = "gold"
    elif eth_skipped:
        eth_label = "ETHUSDT · full context · BASELINES ONLY (declared)"
        eth_card_accent = "red"
    else:
        eth_label = "ETHUSDT · full context · %s PENDING · HistGB baseline" % live_label
        eth_card_accent = "red"
    s6_body = (
        '<div class="chart-grid">'
        '<img class="chart-img" src="%s" alt="UTC-day block bootstrap">' % chart_boot
        + (
        '<div class="side">'
        '<div class="side-card card green"><div class="label">Paired UTC-day block bootstrap</div>'
        '<div class="row"><span>Replicates / blocks</span><b>%s / %s</b></div>'
        '<div class="row"><span>full − 10k BSS Δ</span><b>%s</b></div>'
        '<div class="row"><span>95%% CI</span><b>%s → %s</b></div>'
        '<div class="delta">Interval spanning zero is not promoted.</div></div>'
        '<div class="side-card card %s"><div class="label">%s</div>'
        '<div class="row"><span>PR-AUC</span><b>%s</b></div>'
        '<div class="row"><span>BSS</span><b>%s</b></div>'
        '<div class="row"><span>Cleaned rows</span><b>%s</b></div></div>'
        '<div class="side-card card violet"><div class="label">Optional LSE arm · separate</div>'
        '<div class="delta">ES / SPY RTH rule · code-only fetch with user key · never pooled · credit: Data: London Strategic Edge.</div></div>'
        "</div></div>"
        ) % (
            _int(boot.get("n_replicates")),
            _int(boot.get("n_blocks")),
            _num(comp.get("delta"), signed=True),
            _num(comp.get("ci_low"), signed=True),
            _num(comp.get("ci_high"), signed=True),
            eth_card_accent,
            eth_label,
            _num(eth_full.get("pr_auc")),
            _num(eth_full.get("bss"), signed=True),
            _int(eth.get("rows_total")),
        )
    )
    s6 = demo_video.scene_section(6, total, right="Door 01 · Uncertainty & ETH & LSE", heading="Uncertainty · block bootstrap · ETH · LSE", subheading="1,000-replicate paired UTC-day bootstrap · disjoint step=15 · optional separate LSE arm", body_html=s6_body, pill_html=demo_video.pill("● HONEST UNCERTAINTY"), footer_center="UTC-DAY BLOCK BOOTSTRAP · ETH REDUCED LADDER · LSE SEPARATE", live_text=live_text)

    # Scene 7 — takeaway
    closing_extra = ""
    if scope["pending"]:
        closing_extra += " PENDING live fits: %s." % ", ".join(scope["pending"])
    if scope["skipped"]:
        closing_extra += " Declared baselines-only: %s." % ", ".join(scope["skipped"])
    if charged:
        closing_extra += " Charged but not cached: %s." % "; ".join(
            "%s (%s credits, excluded from metrics)" % (str(e.get("key", "")).replace("|", "/"), _int(e.get("actual_used")))
            for e in charged
        )
    s7_body = (
        demo_video.info_cards(
            [
                ("Scaling", "PR-AUC %s · BSS %s" % (_num(v4_full.get("pr_auc")), _num(v4_full.get("bss"), signed=True)), "%s full context on BTCUSDT test; 10k comparison PR-AUC %s and BSS %s." % (live_label_title, _num(v4_first.get("pr_auc")), _num(v4_first.get("bss"), signed=True))),
                ("Calibration", "ECE10 %s" % _num(v4_full.get("ece")), "Calibration reported next to ranking; HistGB ECE %s and LogReg ECE %s at full context." % (_num((rel_arms.get("hist_gradient_boosting") or {}).get("ece")), _num((rel_arms.get("logistic_regression") or {}).get("ece")))),
                ("Reproducible", "0 new API calls", "Predictions cached in results/live_cache.npz; ./run.sh rebuilds metrics, charts and README from caches. Old ES result archived."),
            ],
            accents=("cyan", "green", "gold"),
        )
        + "<div style=\"height:14px\"></div>"
        + demo_video.closing_block(
            "%s · Binance Vision Spot 1m klines CC BY-NC-SA 4.0 · repo-defined chronological test split %s rows · not a trading claim%s"
            % (live_label_title, _int(btc["split_counts"]["test"]), closing_extra)
        )
    )
    s7 = demo_video.scene_section(7, total, right="Door 01 · Takeaway", heading="Takeaway · scale with discipline", subheading="Context scaling, calibration and honest uncertainty — reproducible from committed caches", body_html=s7_body, pill_html=demo_video.pill(pending_pill_text, "green"), footer_center="DOOR 01 · GO BIG · BINANCE VISION REBUILD", live_text=live_text)

    return demo_video.deck_html("Door 01 — Go Big with TabPFN-4 (Binance Vision rebuild) demo video", [s1, s2, s3, s4, s5, s6, s7])


def write_script(script_path: Path, payload: Dict[str, Any], scenes: Sequence[Dict[str, str]], timeline: Dict[str, Any], video_info: Dict[str, Any], speed: float = 1.15) -> None:
    starts = [float(v) for v in timeline["scene_starts"]]
    total = float(timeline["total_duration"])
    duration = round(float(video_info["duration"]), 1)
    size_mb = round(float(video_info["size"]) / (1024 * 1024), 1)
    clocks = [demo_video.format_clock(v) for v in starts]
    scene_starts_text = ", ".join("%s %s" % (clock, label) for clock, label in zip(clocks, SCENE_LABELS))
    scope = _scope_text(payload)
    lines: List[str] = []
    lines.append("# Door 01 — Video Script (~3 minutes, natural narration pace)")
    lines.append("")
    lines.append("**Krupp Capital · Advent of TabPFN-4 2026**")
    lines.append("")
    lines.append("| | |")
    lines.append("| --- | --- |")
    lines.append("| **Door** | 01 — Go Big with TabPFN-4 (Binance Vision rebuild) |")
    lines.append("| **Target length** | ~%d seconds at natural narration pace (target ≤180, shared hard cap 240) |" % int(round(total)))
    lines.append("| **Format** | Screen recording (16:9, 1080p) + voice-over |")
    lines.append("| **Assets** | `results/btc_ladder_pr_bss.png`, `results/btc_full_reliability.png`, `results/btc_bootstrap_bss.png`, `results/eth_ladder_pr_bss.png`, companion `.html` files, `results/metrics.json`, `results/demo_video.mp4`, `README.md` |")
    lines.append("")
    if scope["complete"]:
        lines.append("> All numbers below are generated from `results/metrics.json` in live TabPFN-4 mode")
        lines.append("> (`live_tabpfn_used: true`; TabPFN-4 `v4_default`, `n_estimators=4`; TabPFN-3.5 at 1M when offered).")
    else:
        lines.append("> **INTERIM CUT — cached live rungs only.** All numbers below are generated from `results/metrics.json`")
        lines.append("> with `live_tabpfn_used: false` and cache status `partial` (%d/%d keys; PENDING: %s)." % (scope["found"], scope["expected"], ", ".join(scope["pending"]) or "none"))
    if scope["skipped"]:
        lines.append("> Declared baselines-only live arms: %s." % ", ".join(scope["skipped"]))
    ledger = payload.get("live_ledger") or {}
    charged = [
        e
        for e in (ledger.get("entries") or [])
        if str(e.get("status") or "") not in ("ok", "failed") and int(e.get("actual_used") or 0) > 0
    ]
    if charged:
        lines.append(
            "> Charged but not cached: %s; daily spend %s of %s credits on %s UTC."
            % (
                "; ".join(
                    "%s (%s credits, %s)"
                    % (str(e.get("key", "")).replace("|", "/"), _int(e.get("actual_used")), e.get("error", "unknown"))
                    for e in charged
                ),
                _int(ledger.get("spent_today")),
                _int(ledger.get("daily_limit")),
                ledger.get("daily_date") or "n/a",
            )
        )
    pending_keys = [(payload.get("meta", {}).get("live_cache") or {}).get("pending_keys") or []]
    if any("v3.5" in str(k) and "1M" in str(k) for k in (pending_keys[0] if pending_keys else [])):
        lines.append(
            "> Local TabPFN-3.5 1M attempt infeasible: MPS OOM at the ~19.7 GiB cap; CPU `fit_with_cache` unfinished after ~29 min; no local probabilities exist."
        )
    lines.append("> Binance Vision data: CC BY-NC-SA 4.0, non-commercial, attribution Binance Vision, no endorsement.")
    lines.append(">")
    lines.append("> **Recorded demo:** [`results/demo_video.mp4`](results/demo_video.mp4) —")
    lines.append("> %s s, 1920×1080 (16:9), H.264 video + AAC stereo voice-over, %s MB." % (duration, size_mb))
    lines.append("> Scene starts: ≈%s. Generated reproducibly by" % scene_starts_text)
    lines.append("> [`src/record_demo_video.py`](src/record_demo_video.py): narration and deck numbers from")
    lines.append("> `results/metrics.json`, shared local neural Kokoro voice `af_heart` (speed %g) from" % speed)
    lines.append("> `../shared/tts_voice.py`, shared KC Terminal deck and ffmpeg pipeline from")
    lines.append("> `../shared/demo_video.py`, optional `hex transcribe` check when `hex` is on PATH; no API calls.")
    lines.append("")
    lines.append("## Scene plan")
    lines.append("")
    lines.append("| Time | Visual | Voice-over |")
    lines.append("| --- | --- | --- |")
    for idx, scene in enumerate(scenes):
        start = starts[idx]
        end = starts[idx + 1] if idx + 1 < len(starts) else total
        time_range = "%s–%s" % (demo_video.format_clock(start), demo_video.format_clock(end))
        reading = str(scene["narration"]).replace('"', "'")
        lines.append('| %s | %s | "%s" |' % (time_range, scene["visual"], reading))
    lines.append("")
    lines.append("## On-screen rules")
    lines.append("")
    lines.append("- Label every result screen as **live TabPFN-4** when `live_tabpfn_used: true`; when `live_tabpfn_used: false`, label it **cached live TabPFN-4** and **LIVE CACHE / PENDING**.")
    lines.append("- Show only repo-defined chronological `test`-split numbers; label the metric and split on screen.")
    lines.append("- Always show a baseline (HistGradientBoosting or Logistic Regression) and a calibration metric (ECE10 or Brier) next to ranking metrics.")
    lines.append("- Disclose: Binance Vision CC BY-NC-SA 4.0 non-commercial with no endorsement; LSE optional arm separate, never pooled, credit Data: London Strategic Edge; old ES result archived; no trading claim.")
    lines.append("- Never show credentials, `.env` contents, raw cache paths, absolute local paths or environment files.")
    lines.append("")
    lines.append("## Checklist")
    lines.append("")
    lines.append("- [x] Within the 180-second target (%s s), 1920×1080, readable chart labels" % duration)
    lines.append("- [x] Dataset, licence and embargo facts match `README.md` and `results/metrics.json`")
    lines.append("- [x] All numbers generated from `results/metrics.json` (%s)" % ("live complete" if scope["complete"] else "interim partial cache with PENDING markers"))
    lines.append("- [x] Baseline, calibration metric and KC Terminal charts shown")
    lines.append("- [x] Reproducible generator `src/record_demo_video.py` (Kokoro voice + shared `demo_video` pipeline, no API calls)")
    lines.append("")
    script_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def record_video(
    *,
    out_path: Path,
    script_path: Path,
    metrics_path: Path,
    results_dir: Path,
    voice: str,
    speed: float,
    work_dir: Path,
    model_dir: Optional[Path] = None,
    hex_check: bool = True,
    allow_partial: bool = False,
) -> Dict[str, Any]:
    payload = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    verify_metrics(payload, allow_partial=allow_partial)
    scenes = build_scenes(payload)
    deck = build_deck_html(payload, Path(results_dir))
    result = demo_video.record_demo(
        out_path=out_path,
        work_dir=work_dir,
        deck_html=deck,
        scenes=[s["narration"] for s in scenes],
        voice=voice,
        speed=speed,
        model_dir=model_dir,
        max_duration=MAX_DURATION_SECONDS,
        hex_check=hex_check,
        expected_terms=HEX_EXPECTED_TERMS,
    )
    write_script(Path(script_path), payload, scenes, result["timeline"], result["video"], speed=speed)
    try:
        readme = make_readme.build_readme(payload, Path(script_path))
        (DOOR_DIR / "README.md").write_text(readme, encoding="utf-8")
    except Exception as exc:  # README refresh is helpful but not fatal to recording
        print("[door01] README refresh skipped: %s" % exc)
    return result


def _add_door_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--script", default=str(DEFAULT_SCRIPT), help="VIDEO_SCRIPT.md path (written after recording).")
    parser.add_argument("--metrics", default=str(DEFAULT_METRICS), help="Live metrics.json path.")
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS), help="Directory with committed chart PNGs.")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Record an explicitly labelled interim cut from a non-empty partial live cache (PENDING markers).",
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    return demo_video.run_video_cli(
        door_label="Door 01",
        description="Record the Door 01 rebuild demo video from metrics.json and committed charts.",
        default_out=DEFAULT_OUT,
        scene_labels=SCENE_LABELS,
        record_fn=record_video,
        door_arguments=_add_door_arguments,
        door_kwargs=lambda args: {
            "script_path": Path(args.script),
            "metrics_path": Path(args.metrics),
            "results_dir": Path(args.results_dir),
            "allow_partial": bool(args.allow_partial),
        },
        argv=argv,
    )


if __name__ == "__main__":
    sys.exit(main())
