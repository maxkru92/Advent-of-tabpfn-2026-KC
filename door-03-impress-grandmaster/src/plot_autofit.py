#!/usr/bin/env python3
"""Door 03 — render the autofit progression KC Terminal Card.

Reads ``results/metrics.json`` and renders ``results/autofit_progression.png``
(2x Retina, 1400x820 px) plus the interactive ``.html`` via
``render_kc_chart(...)`` from ``shared/kc_echarts_renderer.py``.

The chart shows validation & test Brier Skill Score (bars, left axis) and
ROC-AUC (lines, right axis) across the five autofit rounds R0..R4, with a
gold dashed deployment-gate floor at R0 validation BSS.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.kc_echarts_renderer import KC_TOKENS, render_kc_chart  # noqa: E402

DEFAULT_METRICS = DOOR_DIR / "results" / "metrics.json"
DEFAULT_OUT_PNG = DOOR_DIR / "results" / "autofit_progression.png"
DEFAULT_OUT_HTML = DOOR_DIR / "results" / "autofit_progression.html"


def _hex_rgba(color: str, alpha: float) -> str:
    raw = color.lstrip("#")
    r, g, b = int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)
    return "rgba(%d,%d,%d,%.3g)" % (r, g, b, alpha)


def build_option(metrics: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, str]]:
    rounds: List[Dict[str, Any]] = metrics["rounds"]
    labels = [str(item["short_label"]) for item in rounds]
    val_bss = [round(float(item["validation"]["brier_skill_score"]), 4) for item in rounds]
    test_bss = [round(float(item["test"]["brier_skill_score"]), 4) for item in rounds]
    val_roc = [round(float(item["validation"]["roc_auc"]), 4) for item in rounds]
    test_roc = [round(float(item["test"]["roc_auc"]), 4) for item in rounds]
    gate_floor = round(float(rounds[0]["validation"]["brier_skill_score"]), 4)

    bss_values = val_bss + test_bss
    bss_min = 0.0 if min(bss_values) >= 0 else round(min(bss_values) * 1.3, 3)
    bss_max = round(max(bss_values) * 1.35, 3)
    if bss_max <= 0:
        bss_max = round(max(bss_values) + 0.05, 3)
    roc_values = val_roc + test_roc
    roc_min = max(0.0, round(min(roc_values) - 0.03, 3))
    roc_max = min(1.0, round(max(roc_values) + 0.03, 3))

    cyan = KC_TOKENS["cyan"]
    green = KC_TOKENS["green"]
    gold = KC_TOKENS["gold"]
    violet = KC_TOKENS["violet"]
    blue = KC_TOKENS["blue"]

    option: Dict[str, Any] = {
        "grid": {"left": 46, "right": 50, "top": 32, "bottom": 28, "containLabel": False},
        "tooltip": {"trigger": "axis"},
        "xAxis": {"type": "category", "data": labels, "axisLabel": {"interval": 0}},
        "yAxis": [
            {
                "type": "value",
                "name": "BSS",
                "nameGap": 8,
                "nameTextStyle": {"align": "left", "color": cyan},
                "min": bss_min,
                "max": bss_max,
                "splitNumber": 4,
                "axisLabel": {"formatter": "{value}"},
            },
            {
                "type": "value",
                "name": "ROC-AUC",
                "position": "right",
                "nameGap": 8,
                "nameTextStyle": {"align": "right", "color": violet},
                "min": roc_min,
                "max": roc_max,
                "splitLine": {"show": False},
                "axisLine": {"show": True, "lineStyle": {"color": _hex_rgba(violet, 0.4)}},
                "axisLabel": {"color": _hex_rgba(violet, 0.9), "formatter": "{value}"},
            },
        ],
        "series": [
            {
                "name": "Validation BSS",
                "type": "bar",
                "yAxisIndex": 0,
                "data": val_bss,
                "barMaxWidth": 13,
                "barGap": "18%",
                "itemStyle": {"color": _hex_rgba(cyan, 0.55)},
                "emphasis": {"itemStyle": {"color": cyan}},
                "z": 2,
            },
            {
                "name": "Test BSS",
                "type": "bar",
                "yAxisIndex": 0,
                "data": test_bss,
                "barMaxWidth": 13,
                "itemStyle": {"color": _hex_rgba(green, 0.55)},
                "emphasis": {"itemStyle": {"color": green}},
                "z": 2,
            },
            {
                "name": "Validation ROC-AUC",
                "type": "line",
                "yAxisIndex": 1,
                "data": val_roc,
                "symbol": "circle",
                "symbolSize": 6,
                "lineStyle": {"color": violet, "width": 1.8},
                "itemStyle": {"color": violet},
                "z": 5,
            },
            {
                "name": "Test ROC-AUC",
                "type": "line",
                "yAxisIndex": 1,
                "data": test_roc,
                "symbol": "diamond",
                "symbolSize": 7,
                "lineStyle": {"color": blue, "width": 1.8, "type": "dashed"},
                "itemStyle": {"color": blue},
                "z": 5,
            },
            {
                "name": "deployment gate floor",
                "type": "bar",
                "yAxisIndex": 0,
                "data": [],
                "silent": True,
                "markLine": {
                    "silent": True,
                    "symbol": "none",
                    "animation": False,
                    "data": [
                        {
                            "yAxis": gate_floor,
                            "lineStyle": {"color": gold, "type": "dashed", "width": 1.2},
                            "label": {
                                "show": True,
                                "formatter": "GATE FLOOR · R0 BSS %.3f" % gate_floor,
                                "color": gold,
                                "fontSize": 9,
                                "fontFamily": KC_TOKENS["mono"],
                                "position": "insideEndTop",
                            },
                        }
                    ],
                },
            },
        ],
    }

    champion_round = str(metrics["champion_round"])
    champion_test = metrics["champion_test"]
    champion_val = metrics["champion_validation"]
    is_live = bool(metrics.get("meta", {}).get("live_tabpfn_used"))
    if is_live:
        takeaway = (
            "Live TabPFN-4 autofit: the strict validation gate promotes %s (val BSS %.3f vs R0 %.3f); "
            "champion test BSS is %.3f."
            % (champion_round, champion_val["brier_skill_score"], gate_floor, champion_test["brier_skill_score"])
        )
        copy = {
            "title": "Door 03 · Autofit Progression (Live TabPFN-4)",
            "subtitle": "5 rounds · val & test BSS + ROC-AUC · official split · live TabPFN-4 API",
            "takeaway": takeaway,
            "source": "shared/datasets/door15_rel_vol_regime.parquet",
            "metric": "BSS & ROC-AUC by round (live TabPFN-4 API)",
        }
    else:
        takeaway = (
            "Offline-demo autofit: the strict validation gate promotes %s (val BSS %.3f vs R0 %.3f); "
            "champion test BSS is %.3f."
            % (champion_round, champion_val["brier_skill_score"], gate_floor, champion_test["brier_skill_score"])
        )
        copy = {
            "title": "Door 03 · Autofit Progression (Offline Demo)",
            "subtitle": "5 rounds · val & test BSS + ROC-AUC · official split · offline-demo surrogate",
            "takeaway": takeaway,
            "source": "shared/datasets/door15_rel_vol_regime.parquet",
            "metric": "BSS & ROC-AUC by round (offline-demo)",
        }
    return option, copy


def render(metrics_path: Path, out_png: Path, out_html: Path, quiet: bool = False) -> Dict[str, Any]:
    metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    option, copy = build_option(metrics)
    result = render_kc_chart(
        option,
        title=copy["title"],
        subtitle=copy["subtitle"],
        takeaway=copy["takeaway"],
        source=copy["source"],
        rows=int(metrics["data_gate"]["door15"]["rows"]),
        metric=copy["metric"],
        out_png=out_png,
        out_html=out_html,
    )
    if not quiet:
        print(
            "[plot_autofit] wrote %s (%s) and %s"
            % (result["png_path"], result["png_size"], result["html_path"])
        )
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Render Door 03 autofit progression KC Terminal Card.")
    parser.add_argument("--metrics", default=str(DEFAULT_METRICS), help="Path to results/metrics.json.")
    parser.add_argument("--out-png", default=str(DEFAULT_OUT_PNG), help="Output PNG path.")
    parser.add_argument("--out-html", default=str(DEFAULT_OUT_HTML), help="Output HTML path.")
    parser.add_argument("--quiet", action="store_true", help="Suppress the summary output.")
    args = parser.parse_args(argv)
    render(Path(args.metrics), Path(args.out_png), Path(args.out_html), quiet=args.quiet)
    return 0


if __name__ == "__main__":
    sys.exit(main())
