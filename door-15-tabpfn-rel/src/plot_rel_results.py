#!/usr/bin/env python3
"""Render the Door 15 relational comparison chart from results/metrics.json.

Reads the saved metrics file (deterministic given that file) and renders a KC
Orderflow Terminal Card through ``shared/kc_echarts_renderer.render_kc_chart``:
five-arm grouped PR-AUC / Brier Skill Score bars (left axis) plus a violet
Lines-of-Glue-Code line (right axis) and a gold dashed NO-SKILL BSS markLine.
Arm colours encode semantics: cyan = TabPFN-4, green = TabPFN-Rel / best clean
arm, blue = manual GBDT, muted = single-table, red = leaky negative control.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

SRC_DIR = Path(__file__).resolve().parent
DOOR_DIR = SRC_DIR.parent
REPO_ROOT = DOOR_DIR.parent
for _path in (str(SRC_DIR), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from shared.kc_echarts_renderer import KC_TOKENS, render_kc_chart  # noqa: E402

DEFAULT_METRICS_PATH = DOOR_DIR / "results" / "metrics.json"
DEFAULT_RESULTS_DIR = DOOR_DIR / "results"
STEM = "rel_vs_flattened_gbdt"
ARM_ORDER = (
    "single_table",
    "manual_flattening_gbdt",
    "manual_flattening_tabpfn4",
    "tabpfn_rel",
    "leaky_naive_join",
)
ELIGIBLE_ARMS = ARM_ORDER[:-1]


def _rgba(color: str, alpha: float) -> str:
    raw = str(color).lstrip("#")
    r, g, b = int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)
    return "rgba(%d,%d,%d,%.3g)" % (r, g, b, alpha)


def _arm_colors() -> List[str]:
    return [
        KC_TOKENS["muted"],
        KC_TOKENS["blue"],
        KC_TOKENS["cyan"],
        KC_TOKENS["green"],
        KC_TOKENS["red"],
    ]


def _category_labels(metrics: Dict[str, Any]) -> List[str]:
    live = bool(metrics.get("meta", {}).get("live_tabpfn_used"))
    rel_suffix = "" if live else " off"
    return [
        "Single-Table",
        "Manual+GBDT",
        "Manual+PFN4",
        "TabPFN-Rel" + rel_suffix,
        "Leaky TRAP",
    ]


def _legend_names(metrics: Dict[str, Any]) -> List[str]:
    live = bool(metrics.get("meta", {}).get("live_tabpfn_used"))
    mode = "live" if live else "offline demo"
    return [
        "Single-Table",
        "Manual Flatten + GBDT",
        "Manual PIT + TabPFN-4",
        "TabPFN-Rel (%s)" % mode,
        "Leaky Join (TRAP)",
    ]


def build_chart_option(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Return the ECharts option for the five-arm relational benchmark comparison."""
    arms = metrics["arms"]
    complexity = metrics["complexity"]
    colors = _arm_colors()
    violet = KC_TOKENS["violet"]
    gold = KC_TOKENS["gold"]
    mono = KC_TOKENS["mono"]
    text = KC_TOKENS["text"]

    pr_auc = [float(arms[key]["metrics"]["pr_auc"]) for key in ARM_ORDER]
    bss = [float(arms[key]["metrics"]["brier_skill_score"]) for key in ARM_ORDER]
    glue_loc = [int(complexity[key]["lines_of_glue_code"]) for key in ARM_ORDER]

    def bar_data(values: Sequence[float], alpha: float) -> list:
        return [
            {
                "value": round(value, 3),
                "itemStyle": {"color": _rgba(colors[i], alpha)},
            }
            for i, value in enumerate(values)
        ]

    y_min = min(-0.05, math.floor((min(pr_auc + bss) - 0.02) * 10.0) / 10.0)
    y_max = max(0.5, math.ceil((max(pr_auc + bss) + 0.05) * 10.0) / 10.0)
    loc_max = max(20, int(math.ceil((max(glue_loc + [10]) * 1.15) / 50.0) * 50))

    option: Dict[str, Any] = {
        "grid": {"left": 46, "right": 50, "top": 34, "bottom": 30, "containLabel": False},
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow", "shadowStyle": {"color": "rgba(0,229,255,0.05)"}},
        },
        "xAxis": {
            "type": "category",
            "data": _category_labels(metrics),
            "axisLabel": {"interval": 0, "fontSize": 8},
        },
        "yAxis": [
            {
                "type": "value",
                "name": "PR-AUC / BSS",
                "nameGap": 8,
                "nameTextStyle": {"align": "left"},
                "min": y_min,
                "max": y_max,
                "splitNumber": 5,
            },
            {
                "type": "value",
                "name": "LOC (glue)",
                "position": "right",
                "min": 0,
                "max": loc_max,
                "splitLine": {"show": False},
                "axisLine": {"show": True, "lineStyle": {"color": _rgba(violet, 0.35)}},
                "axisLabel": {"color": _rgba(violet, 0.9)},
                "nameTextStyle": {"color": _rgba(violet, 0.9), "align": "right"},
            },
        ],
        "series": [
            {
                "name": "PR-AUC (test)",
                "type": "bar",
                "yAxisIndex": 0,
                "data": bar_data(pr_auc, 0.68),
                "barMaxWidth": 8,
                "barGap": "18%",
                "label": {
                    "show": True,
                    "position": "top",
                    "fontSize": 7,
                    "fontFamily": mono,
                    "color": text,
                    "formatter": "{c}",
                },
                "markLine": {
                    "silent": True,
                    "symbol": "none",
                    "data": [
                        {
                            "yAxis": 0,
                            "lineStyle": {"color": gold, "type": "dashed", "width": 1.2},
                            "label": {
                                "show": True,
                                "formatter": "NO-SKILL BSS 0.00",
                                "color": gold,
                                "fontSize": 8,
                                "fontFamily": mono,
                                "position": "insideStartTop",
                            },
                        }
                    ],
                },
            },
            {
                "name": "Brier Skill Score (test)",
                "type": "bar",
                "yAxisIndex": 0,
                "data": bar_data(bss, 0.32),
                "barMaxWidth": 8,
                "label": {
                    "show": True,
                    "position": "top",
                    "fontSize": 7,
                    "fontFamily": mono,
                    "color": _rgba(text, 0.8),
                    "formatter": "{c}",
                },
            },
            {
                "name": "Lines of glue code (right)",
                "type": "line",
                "yAxisIndex": 1,
                "data": glue_loc,
                "symbol": "circle",
                "symbolSize": 6,
                "lineStyle": {"color": violet, "width": 1.8},
                "itemStyle": {"color": violet},
                "label": {
                    "show": True,
                    "position": "right",
                    "distance": 4,
                    "fontSize": 8,
                    "fontFamily": mono,
                    "color": _rgba(violet, 0.95),
                },
                "z": 5,
            },
        ],
    }
    return option


def render_chart(
    metrics: Optional[Dict[str, Any]] = None,
    out_dir: Optional[Path] = None,
    metrics_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Render PNG + HTML chart for the Door 15 relational benchmark."""
    if metrics is None:
        source_path = Path(metrics_path) if metrics_path is not None else DEFAULT_METRICS_PATH
        metrics = json.loads(source_path.read_text(encoding="utf-8"))
    target_dir = Path(out_dir) if out_dir is not None else DEFAULT_RESULTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    arms = metrics["arms"]
    complexity = metrics["complexity"]
    live = bool(metrics.get("meta", {}).get("live_tabpfn_used"))
    mode_label = "live TabPFN-4 API" if live else "offline-demo"
    best_key = max(
        ELIGIBLE_ARMS,
        key=lambda k: (
            float(arms[k]["metrics"]["pr_auc"] or -1.0),
            float(arms[k]["metrics"]["brier_skill_score"] or -9.0),
        ),
    )
    best_m = arms[best_key]["metrics"]
    leak_m = arms["leaky_naive_join"]["metrics"]
    clean_m = arms["manual_flattening_gbdt"]["metrics"]
    noc = float(complexity["tabpfn_rel"]["lines_of_glue_code"])
    noc_man = float(complexity["manual_flattening_gbdt"]["lines_of_glue_code"])
    takeaway = (
        "%s: %s leads clean arms at PR-AUC %.3f (BSS %+.3f); leaky join inflates ROC-AUC by %+.3f "
        "(PR-AUC %+.3f) and is excluded as a TRAP; TabPFN-Rel needs %d glue LOC vs %d manual."
        % (
            "Live" if live else "Offline demo",
            arms[best_key]["label"].split(" · ")[0],
            float(best_m["pr_auc"]),
            float(best_m["brier_skill_score"]),
            float(leak_m["roc_auc"]) - float(clean_m["roc_auc"]),
            float(leak_m["pr_auc"]) - float(clean_m["pr_auc"]),
            int(noc),
            int(noc_man),
        )
    )
    option = build_chart_option(metrics)
    png_path = target_dir / (STEM + ".png")
    html_path = target_dir / (STEM + ".html")
    legend_names = _legend_names(metrics)
    legend = [
        {"name": legend_names[i], "color": _arm_colors()[i], "kind": "bar"}
        for i in range(5)
    ]
    legend += [
        {"name": "Lines of glue code", "color": KC_TOKENS["violet"], "kind": "line"},
        {"name": "NO-SKILL BSS 0.00", "color": KC_TOKENS["gold"], "kind": "dash"},
    ]
    return render_kc_chart(
        option,
        title="Door 15 · TabPFN-Rel vs manual flattening",
        subtitle=(
            "624 test rows · PR-AUC / BSS bars · glue LOC line · %s"
            % ("live mode" if live else "offline-demo mode")
        ),
        takeaway=takeaway,
        source="door-15-tabpfn-rel/results/metrics.json",
        rows=int(arms["tabpfn_rel"]["rows_test"]),
        metric="PR-AUC · Brier Skill Score · glue LOC (%s)"
        % ("live" if live else "offline-demo"),
        out_png=png_path,
        out_html=html_path,
        legend=legend,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Render Door 15 relational comparison chart.")
    parser.add_argument("--metrics", default=str(DEFAULT_METRICS_PATH), help="Metrics JSON path.")
    parser.add_argument("--out-dir", default=None, help="Output directory (default: door results/).")
    args = parser.parse_args(argv)
    result = render_chart(out_dir=Path(args.out_dir) if args.out_dir else None, metrics_path=Path(args.metrics))
    print("[door15] chart PNG : %s (%dx%d)" % (result["png_path"], result["png_size"][0], result["png_size"][1]))
    print("[door15] chart HTML: %s" % result["html_path"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
