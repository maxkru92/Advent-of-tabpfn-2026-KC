#!/usr/bin/env python3
"""Render the Door 01 KC Terminal charts from results/metrics.json.

Charts (all Apache ECharts via shared/kc_echarts_renderer.render_kc_chart):
1. btc_ladder_pr_bss      - BTCUSDT context ladder PR-AUC / BSS vs context rows
2. btc_full_reliability   - full-context reliability diagram (ECE10 bins)
3. btc_bootstrap_bss      - paired UTC-day block bootstrap BSS deltas with CI labels
4. eth_ladder_pr_bss      - ETHUSDT reduced context ladder
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.kc_echarts_renderer import KC_TOKENS, render_kc_chart  # noqa: E402

DEFAULT_METRICS = DOOR_DIR / "results" / "metrics.json"
DEFAULT_OUT_DIR = DOOR_DIR / "results"
V4_ARM = "tabpfn4_v4"
HGB_ARM = "hist_gradient_boosting"
LOGREG_ARM = "logistic_regression"


def _rgba(hex_color: str, alpha: float) -> str:
    raw = str(hex_color).lstrip("#")
    r, g, b = int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)
    return "rgba(%d,%d,%d,%.3g)" % (r, g, b, max(0.0, min(1.0, alpha)))


def _load(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _num(value: Optional[float], digits: int = 4) -> str:
    if value is None:
        return "n/a"
    return ("%." + str(digits) + "f") % float(value)


def _signed(value: Optional[float], digits: int = 4) -> str:
    if value is None:
        return "n/a"
    return ("%+." + str(digits) + "f") % float(value)


def _pending_label(key: str) -> str:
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


def _rung_series(symbol_block: Dict[str, Any], arm_id: str, metric: str) -> Tuple[List[str], List[Optional[float]], List[int], int]:
    labels: List[str] = []
    values: List[Optional[float]] = []
    rows: List[int] = []
    for rung in symbol_block["rungs"]:
        label = rung["context"]["label"]
        arm = rung["arms"].get(arm_id)
        labels.append(label)
        values.append(None if arm is None else arm["metrics"].get(metric))
        rows.append(int(rung["context"]["actual_rows"]))
    return labels, values, rows, len(labels)


def _line_series(name: str, data: List[Optional[float]], color: str, axis: int, dashed: bool = False) -> Dict[str, Any]:
    style: Dict[str, Any] = {"width": 2.0 if axis == 0 else 1.7, "color": color}
    if dashed:
        style["type"] = "dashed"
    return {
        "name": name,
        "type": "line",
        "yAxisIndex": axis,
        "data": data,
        "symbol": "circle",
        "symbolSize": 6,
        "smooth": 0.12,
        "lineStyle": style,
        "itemStyle": {"color": color},
        "z": 5 if axis == 0 else 4,
    }


def build_ladder_option(payload: Dict[str, Any], symbol: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    symbol_block = payload["symbols"][symbol]
    arm = V4_ARM if any(V4_ARM in r["arms"] for r in symbol_block["rungs"]) else HGB_ARM
    labels, pr_primary, rows, _ = _rung_series(symbol_block, arm, "pr_auc")
    _, bss_primary, _, _ = _rung_series(symbol_block, arm, "bss")
    skipped_set = {
        str(item.get("label"))
        for item in payload.get("skipped_live_fits") or []
        if item.get("symbol") == symbol and item.get("arm") == V4_ARM
    }
    missing_labels = [r["context"]["label"] for r in symbol_block["rungs"] if V4_ARM not in r["arms"]]
    pending_labels = [label for label in missing_labels if label not in skipped_set]
    skipped_labels = [label for label in missing_labels if label in skipped_set]
    _, pr_hgb, _, _ = _rung_series(symbol_block, HGB_ARM, "pr_auc")
    _, bss_hgb, _, _ = _rung_series(symbol_block, HGB_ARM, "bss")
    _, pr_logreg, _, _ = _rung_series(symbol_block, LOGREG_ARM, "pr_auc")

    cyan, red, blue, gold = KC_TOKENS["cyan"], KC_TOKENS["red"], KC_TOKENS["blue"], KC_TOKENS["gold"]
    primary_label = "TabPFN-4" if arm == V4_ARM else "HistGB"

    series: List[Dict[str, Any]] = [
        _line_series("%s PR-AUC" % primary_label, pr_primary, cyan, 0),
        _line_series("HistGB PR-AUC", pr_hgb, red, 0),
        _line_series("LogReg PR-AUC", pr_logreg, blue, 0),
        _line_series("%s BSS" % primary_label, bss_primary, cyan, 1, dashed=True),
        _line_series("HistGB BSS", bss_hgb, red, 1, dashed=True),
    ]
    marker = labels[0] if labels else None
    if marker is not None:
        series.append(
            {
                "name": "context marker",
                "type": "line",
                "yAxisIndex": 0,
                "data": [],
                "silent": True,
                "markLine": {
                    "silent": True,
                    "symbol": "none",
                    "data": [
                        {
                            "xAxis": marker,
                            "lineStyle": {"color": gold, "type": "dashed", "width": 1.2},
                            "label": {"show": True, "formatter": "SMALLEST CONTEXT", "color": gold, "position": "insideEndTop"},
                        }
                    ],
                },
            }
        )
    option = {
        "grid": {"left": 46, "right": 48, "top": 36, "bottom": 28, "containLabel": False},
        "tooltip": {"trigger": "axis"},
        "xAxis": {"type": "category", "data": labels, "axisLabel": {"interval": 0}},
        "yAxis": [
            {"type": "value", "name": "PR-AUC", "splitNumber": 4, "scale": True},
            {
                "type": "value",
                "name": "BSS",
                "position": "right",
                "splitLine": {"show": False},
                "axisLine": {"show": True, "lineStyle": {"color": _rgba(KC_TOKENS["text"], 0.3)}},
                "axisLabel": {"color": KC_TOKENS["text"]},
                "nameTextStyle": {"color": KC_TOKENS["text"], "align": "right"},
                "scale": True,
            },
        ],
        "series": series,
    }
    test_rows = int(payload["symbols"][symbol]["split_counts"]["test"])
    full_rung = symbol_block["rungs"][-1]
    first_rung = symbol_block["rungs"][0]
    full_arm = full_rung["arms"].get(arm, {}).get("metrics", {})
    first_arm = first_rung["arms"].get(arm, {}).get("metrics", {})
    cache_meta = payload["meta"].get("live_cache") or {}
    cache_status = cache_meta.get("status") or ("complete" if payload["meta"].get("live_tabpfn_used") else "empty")
    pending_text = ", ".join(pending_labels)
    skipped_text = ", ".join(skipped_labels)
    if cache_status == "complete":
        mode_tag = "live TabPFN-4"
    elif arm == V4_ARM:
        parts = []
        if pending_labels:
            parts.append("PENDING: %s" % pending_text)
        if skipped_labels:
            parts.append("BASELINES ONLY: %s" % skipped_text)
        mode_tag = " · ".join(parts) if parts else "live TabPFN-4"
    else:
        mode_tag = "TabPFN-4 PENDING"
    if arm == V4_ARM:
        takeaway = "%s full context reaches PR-AUC %s and BSS %s, versus PR-AUC %s and BSS %s at %s." % (
            primary_label,
            _num(full_arm.get("pr_auc")),
            _signed(full_arm.get("bss")),
            _num(first_arm.get("pr_auc")),
            _signed(first_arm.get("bss")),
            first_rung["context"]["label"],
        )
        if pending_labels:
            takeaway += " PENDING live fits: %s." % pending_text
        if skipped_labels:
            takeaway += " Declared baselines-only: %s." % skipped_text
    else:
        takeaway = (
            "Live TabPFN-4 PENDING for %s. HistGB baseline full context reaches PR-AUC %s and BSS %s, versus PR-AUC %s and BSS %s at %s."
            % (
                pending_text,
                _num(full_arm.get("pr_auc")),
                _signed(full_arm.get("bss")),
                _num(first_arm.get("pr_auc")),
                _signed(first_arm.get("bss")),
                first_rung["context"]["label"],
            )
        )
    copy = {
        "title": "Door 01 · %s ladder (%s)" % (symbol, mode_tag),
        "subtitle": "%s PR-AUC (L) & BSS (R) vs context · test %s rows" % (primary_label, format(test_rows, ",")),
        "takeaway": takeaway,
        "source": "results/metrics.json",
        "rows": test_rows,
        "metric": "PR-AUC · BSS (test)",
    }
    return option, copy


def build_reliability_option(payload: Dict[str, Any]) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
    block = payload.get("reliability_primary_full") or {}
    arms = block.get("arms") or {}
    if not arms:
        return None
    cyan, red, blue, gold, muted = KC_TOKENS["cyan"], KC_TOKENS["red"], KC_TOKENS["blue"], KC_TOKENS["gold"], KC_TOKENS["muted"]

    def points(arm_id: str) -> List[List[float]]:
        bins = arms[arm_id].get("bins") or []
        return [[b["mean_predicted"], b["observed_frequency"]] for b in bins]

    def line(name: str, data: List[List[float]], color: str, width: float = 2.0) -> Dict[str, Any]:
        return {
            "name": name,
            "type": "line",
            "data": data,
            "symbol": "circle",
            "symbolSize": 7,
            "smooth": False,
            "lineStyle": {"color": color, "width": width},
            "itemStyle": {"color": color},
        }

    series: List[Dict[str, Any]] = []
    if V4_ARM in arms:
        series.append(line("TabPFN-4 · full", points(V4_ARM), cyan, 2.2))
    if HGB_ARM in arms:
        series.append(line("HistGB · full", points(HGB_ARM), red))
    if LOGREG_ARM in arms:
        series.append(line("LogReg · full", points(LOGREG_ARM), blue))
    series.append(
        {
            "name": "Perfect calibration",
            "type": "line",
            "data": [[0.0, 0.0], [1.0, 1.0]],
            "symbol": "none",
            "silent": True,
            "lineStyle": {"color": gold, "type": "dashed", "width": 1.2},
            "itemStyle": {"color": gold},
        }
    )
    option = {
        "grid": {"left": 52, "right": 26, "top": 36, "bottom": 44, "containLabel": False},
        "tooltip": {"trigger": "item"},
        "xAxis": {
            "type": "value",
            "min": 0,
            "max": 1,
            "splitNumber": 5,
            "name": "PREDICTED PROBABILITY",
            "nameLocation": "middle",
            "nameGap": 24,
        },
        "yAxis": {"type": "value", "min": 0, "max": 1, "splitNumber": 5, "name": "OBSERVED FREQ.", "nameTextStyle": {"align": "left"}, "nameGap": 8},
        "series": series,
    }
    parts = []
    for arm_id, label in ((V4_ARM, "TabPFN-4"), (HGB_ARM, "HistGB"), (LOGREG_ARM, "LogReg")):
        if arm_id in arms:
            parts.append("%s ECE %s" % (label, _num(arms[arm_id].get("ece"))))
    copy = {
        "title": "Door 01 · Full-context reliability (BTCUSDT test)",
        "subtitle": "Decile bins · %s rows · lower ECE is better" % format(int(block.get("n_test", 0)), ","),
        "takeaway": "Full-context calibration on BTCUSDT test: %s." % ", ".join(parts),
        "source": "results/metrics.json",
        "rows": int(block.get("n_test", 0)),
        "metric": "ECE10 reliability",
    }
    return option, copy


def build_bootstrap_option(payload: Dict[str, Any]) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
    boot = payload.get("utc_day_block_bootstrap") or {}
    comparisons = boot.get("comparisons") or {}
    rows: List[Tuple[str, Dict[str, Any]]] = []
    for name, comp in comparisons.items():
        bss = (comp.get("metrics") or {}).get("bss")
        if bss is not None:
            rows.append((name, bss))
    if not rows:
        return None
    labels = [name.replace("_minus_", " − ").replace("_full", " · full").replace("_", " ") for name, _ in rows]
    values = [row[1]["delta"] for row in rows]
    data_items = []
    green, red, muted = KC_TOKENS["green"], KC_TOKENS["red"], KC_TOKENS["muted"]
    for idx, (name, bss) in enumerate(rows):
        delta = float(bss["delta"])
        lo, hi = float(bss["ci_low"]), float(bss["ci_high"])
        if lo > 0:
            color, alpha = green, 0.62
        elif hi < 0:
            color, alpha = red, 0.62
        else:
            color, alpha = muted, 0.62
        data_items.append(
            {
                "value": round(delta, 6),
                "itemStyle": {"color": _rgba(color, alpha)},
                "label": {
                    "show": True,
                    "position": "right" if delta >= 0 else "left",
                    "formatter": "%s  [%s, %s]" % (_signed(delta), _signed(lo), _signed(hi)),
                    "color": KC_TOKENS["text"],
                },
            }
        )
    option = {
        "grid": {"left": 170, "right": 190, "top": 30, "bottom": 30, "containLabel": False},
        "tooltip": {"trigger": "axis"},
        "xAxis": {"type": "value", "name": "Δ BSS", "splitNumber": 4},
        "yAxis": {"type": "category", "data": labels, "axisLabel": {"interval": 0}},
        "series": [
            {
                "name": "Δ BSS (left − right)",
                "type": "bar",
                "data": data_items,
                "barMaxWidth": 16,
                "markLine": {
                    "silent": True,
                    "symbol": "none",
                    "data": [
                        {
                            "xAxis": 0,
                            "lineStyle": {"color": KC_TOKENS["gold"], "type": "dashed", "width": 1.2},
                            "label": {"show": True, "formatter": "ZERO", "color": KC_TOKENS["gold"], "position": "end"},
                        }
                    ],
                },
            }
        ],
    }
    cache_meta = payload["meta"].get("live_cache") or {}
    extra = ""
    if cache_meta.get("status") == "partial":
        extra = " PENDING live fits: %d (see README)." % len(cache_meta.get("pending_keys") or [])
    copy = {
        "title": "Door 01 · Paired UTC-day block bootstrap (BTCUSDT test)",
        "subtitle": "%d replicates · %s UTC-day blocks · %s rows · ΔBSS with 95%% CI" % (
            int(boot.get("n_replicates", 0)), format(int(boot.get("n_blocks", 0)), ","), format(int(boot.get("n_rows", 0)), ",")
        ),
        "takeaway": "Paired UTC-day block bootstrap separates real BSS shifts from noise; intervals that span zero are not promoted." + extra,
        "source": "results/metrics.json",
        "rows": int(boot.get("n_rows", 0)),
        "metric": "ΔBSS (95% CI)",
    }
    return option, copy


def render_all(metrics_path: Path = DEFAULT_METRICS, out_dir: Path = DEFAULT_OUT_DIR) -> List[str]:
    payload = _load(metrics_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[str] = []

    def emit(name: str, option: Dict[str, Any], copy: Dict[str, Any]) -> None:
        png = out_dir / ("%s.png" % name)
        html = out_dir / ("%s.html" % name)
        render_kc_chart(
            option,
            title=copy["title"],
            subtitle=copy["subtitle"],
            takeaway=copy["takeaway"],
            source=copy["source"],
            rows=copy["rows"],
            metric=copy["metric"],
            out_png=str(png),
            out_html=str(html),
        )
        written.append(name)

    for symbol, name in (("BTCUSDT", "btc_ladder_pr_bss"), ("ETHUSDT", "eth_ladder_pr_bss")):
        if symbol in payload.get("symbols", {}):
            option, copy = build_ladder_option(payload, symbol)
            emit(name, option, copy)
    rel = build_reliability_option(payload)
    if rel is not None:
        emit("btc_full_reliability", rel[0], rel[1])
    boot = build_bootstrap_option(payload)
    if boot is not None:
        emit("btc_bootstrap_bss", boot[0], boot[1])
    return written


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Render Door 01 KC ECharts charts from results/metrics.json")
    parser.add_argument("--metrics", default=str(DEFAULT_METRICS))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = parser.parse_args(argv)
    written = render_all(Path(args.metrics), Path(args.out_dir))
    print("[door01] charts: %s" % ", ".join(written))
    return 0


if __name__ == "__main__":
    sys.exit(main())
