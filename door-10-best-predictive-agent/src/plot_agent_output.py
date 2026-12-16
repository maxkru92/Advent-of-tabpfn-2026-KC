#!/usr/bin/env python3
"""Render the Door 10 agent prediction chart from results/metrics.json.

Uses only shared/kc_echarts_renderer.py -> render_kc_chart (KC Terminal Card,
mandatory bottom legend, 2× Retina PNG + interactive HTML). The script reads
saved metrics so the chart is deterministic given results/metrics.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent
for path in (str(DOOR_DIR), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from shared.kc_echarts_renderer import KC_TOKENS, render_kc_chart  # noqa: E402

METRICS_PATH = DOOR_DIR / "results" / "metrics.json"
OUT_PNG = DOOR_DIR / "results" / "agent_prediction_output.png"
OUT_HTML = DOOR_DIR / "results" / "agent_prediction_output.html"


def build_chart(metrics: Dict[str, Any]) -> None:
    windows: List[Dict[str, Any]] = sorted(
        metrics.get("context_windows", []), key=lambda w: (-float(w["probability"]), str(w["label"]))
    )
    if not windows:
        raise RuntimeError("results/metrics.json has no context_windows; run benchmark_agent.py first")
    threshold = float(metrics["meta"].get("action_threshold", 0.58))
    n_total = int(metrics.get("context_windows_total", len(windows)))
    n_above = int(metrics.get("context_windows_above_threshold", sum(1 for w in windows if float(w["probability"]) >= threshold)))

    labels = [str(w["label"]) for w in windows]
    probs = [round(float(w["probability"]), 3) for w in windows]
    lows = [round(float(w["ci_low"]), 3) for w in windows]
    widths = [round(max(0.01, float(w["ci_high"]) - float(w["ci_low"])), 3) for w in windows]

    top = windows[0]
    is_live = bool(metrics.get("meta", {}).get("live_tabpfn_used"))
    engine_short = "live TabPFN-4" if is_live else "offline-demo surrogate"
    line_name = "Calibrated probability · live TabPFN-4" if is_live else "Calibrated probability · offline demo"
    takeaway = (
        "%d of %d 0DTE windows clear the %.2f action threshold, led by %s at P=%.2f (%s)."
        % (n_above, n_total, threshold, top["label"], float(top["probability"]), engine_short)
    )
    subtitle = f"0DTE test windows · calibrated P(target=1) + 90% CI · {engine_short}"
    if len(subtitle) > 85:
        subtitle = f"0DTE test windows · calibrated P(target=1) + 90% CI · {'live' if is_live else 'offline demo'}"

    option: Dict[str, Any] = {
        "grid": {"left": 44, "right": 24, "top": 30, "bottom": 44, "containLabel": False},
        "tooltip": {"trigger": "axis"},
        "xAxis": {
            "type": "category",
            "data": labels,
            "axisLabel": {"interval": 0, "rotate": 20, "hideOverlap": False},
        },
        "yAxis": {
            "type": "value",
            "min": 0,
            "max": 1,
            "splitNumber": 5,
            "name": "PROBABILITY",
            "nameGap": 8,
            "nameTextStyle": {"align": "left"},
        },
        "series": [
            {
                "name": "90% CI band",
                "type": "bar",
                "stack": "ci",
                "data": lows,
                "barWidth": 22,
                "silent": True,
                "z": 1,
                "itemStyle": {"color": "rgba(0,0,0,0)"},
            },
            {
                "name": "90% CI band",
                "type": "bar",
                "stack": "ci",
                "data": widths,
                "barWidth": 22,
                "silent": True,
                "z": 1,
                "itemStyle": {"color": "rgba(0,229,255,0.16)"},
            },
            {
                "name": line_name,
                "type": "line",
                "data": probs,
                "symbol": "circle",
                "symbolSize": 7,
                "smooth": False,
                "lineStyle": {"color": KC_TOKENS["cyan"], "width": 1.8},
                "itemStyle": {"color": KC_TOKENS["cyan"]},
                "z": 5,
                "markLine": {
                    "silent": True,
                    "symbol": "none",
                    "data": [
                        {
                            "yAxis": threshold,
                            "lineStyle": {"color": KC_TOKENS["gold"], "type": "dashed", "width": 1.2},
                            "label": {
                                "show": True,
                                "formatter": "ACTION THRESHOLD %.2f" % threshold,
                                "color": KC_TOKENS["gold"],
                                "fontSize": 9,
                                "fontFamily": KC_TOKENS["mono"],
                                "position": "insideStartTop",
                            },
                        }
                    ],
                },
            },
        ],
    }
    legend = [
        {"name": line_name, "color": KC_TOKENS["cyan"], "kind": "line"},
        {"name": "90% CI band", "color": KC_TOKENS["cyan"], "kind": "band"},
        {"name": "Action threshold %.2f" % threshold, "color": KC_TOKENS["gold"], "kind": "dash"},
    ]
    result = render_kc_chart(
        option,
        title="Door 10 · Agent Breakout Contexts (%s)" % ("live" if is_live else "offline"),
        subtitle=subtitle,
        takeaway=takeaway,
        source="shared/datasets/door08_tabpfn4_thinking.parquet",
        rows=int(metrics["dataset"]["split_counts"]["test"]),
        metric="calibrated P(target=1) · 90% CI",
        out_png=OUT_PNG,
        out_html=OUT_HTML,
        legend=legend,
    )
    print("[door10] chart PNG : %s (%dx%d)" % (result["png_path"], result["png_size"][0], result["png_size"][1]))
    print("[door10] chart HTML: %s" % result["html_path"])


def main() -> int:
    if not METRICS_PATH.is_file():
        print("[door10] ERROR: results/metrics.json missing; run src/benchmark_agent.py --offline-demo first", file=sys.stderr)
        return 1
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    build_chart(metrics)
    return 0


if __name__ == "__main__":
    sys.exit(main())
