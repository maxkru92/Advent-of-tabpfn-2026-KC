#!/usr/bin/env python3
"""Door 08 — KC Orderflow Terminal ECharts for the Thinking benchmark.

Reads ``results/metrics.json`` (written by ``benchmark_thinking.py``) and renders
two deterministic KC Terminal Cards via ``shared/kc_echarts_renderer.py``:

1. ``results/pareto_thinking_tradeoff.png`` + ``.html``
   Brier Skill Score (test) vs mean latency per tick (ms, log scale) with the
   adaptive KC hybrid gate and the 200 ms live-trading latency budget markLine.
2. ``results/regime_thinking_delta.png`` + ``.html``
   Brier improvement (OFF − model, positive = better) split by horizon.

All numbers come from metrics.json; charts are deterministic given that file.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:  # package mode
    from .data import DATASET_REL, DOOR_DIR, REPO_ROOT
except ImportError:  # direct script mode
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from data import DATASET_REL, DOOR_DIR, REPO_ROOT  # type: ignore

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.kc_echarts_renderer import KC_TOKENS, render_kc_chart  # noqa: E402

RESULTS_DIR = DOOR_DIR / "results"
DEFAULT_METRICS_PATH = RESULTS_DIR / "metrics.json"
TEST_ROWS = 648


def _rgba(hex_color: str, alpha: float) -> str:
    value = str(hex_color).lstrip("#")
    r, g, b = (int(value[i : i + 2], 16) for i in (0, 2, 4))
    return "rgba(%d,%d,%d,%.3g)" % (r, g, b, float(alpha))


def _fmt_signed(value: float, digits: int = 3) -> str:
    return ("%+." + str(digits) + "f") % float(value)


def build_pareto_option(metrics: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return (echarts option, render kwargs) for the Pareto / latency chart."""
    pooled = metrics["metrics"]["pooled"]["test"]
    latency = metrics["latency"]
    rows_plotted = int(pooled["thinking_off"]["n_rows"])
    variants = [
        ("thinking_off", "Thinking OFF · offline demo", KC_TOKENS["blue"], 0, "OFF"),
        ("thinking_on", "Thinking ON · offline demo", KC_TOKENS["cyan"], -14, "ON"),
        ("hybrid", "Adaptive KC Hybrid · offline demo", KC_TOKENS["green"], 16, "HYB"),
    ]
    series: List[Dict[str, Any]] = []
    points: Dict[str, Tuple[float, float]] = {}
    for key, label, color, label_offset, _short in variants:
        x = float(latency[key]["mean_ms"])
        y = float(pooled[key]["bss"])
        points[key] = (x, y)
        series.append(
            {
                "name": label,
                "type": "scatter",
                "symbol": "circle",
                "symbolSize": 12,
                "data": [[round(x, 4), round(y, 6)]],
                "itemStyle": {"color": color, "borderColor": KC_TOKENS["bg"], "borderWidth": 2},
                "label": {
                    "show": True,
                    "position": "top",
                    "distance": 8,
                    "formatter": "%s\nBSS %s" % (label.split(" · ")[0], _fmt_signed(y)),
                    "color": color,
                    "fontSize": 8,
                    "fontFamily": "ui-monospace, Menlo, monospace",
                    "lineHeight": 11,
                },
                "labelLayout": {"moveOverlap": "shiftY"},
                "z": 5,
            }
        )
    # Gold dashed 200 ms live-trading latency budget + silent zero-skill reference.
    series[0]["markLine"] = {
        "silent": True,
        "symbol": "none",
        "animation": False,
        "data": [
            {
                "xAxis": 200,
                "lineStyle": {"color": KC_TOKENS["gold"], "type": "dashed", "width": 1.2},
                "label": {
                    "show": True,
                    "formatter": "LIVE BUDGET 200 ms",
                    "position": "insideEndTop",
                    "color": KC_TOKENS["gold"],
                    "fontSize": 8,
                    "fontFamily": "ui-monospace, Menlo, monospace",
                },
            },
            {
                "yAxis": 0,
                "lineStyle": {"color": _rgba(KC_TOKENS["muted"], 0.55), "type": "dashed", "width": 1.0},
                "label": {"show": False},
            },
        ],
    }
    legend = [
        {"name": "Thinking OFF · offline demo", "color": KC_TOKENS["blue"], "kind": "dot"},
        {"name": "Thinking ON · offline demo", "color": KC_TOKENS["cyan"], "kind": "dot"},
        {"name": "Adaptive KC Hybrid · offline demo", "color": KC_TOKENS["green"], "kind": "dot"},
        {"name": "Live latency budget 200 ms", "color": KC_TOKENS["gold"], "kind": "dash"},
    ]
    bss_values = [p[1] for p in points.values()]
    y_min = math.floor((min(bss_values + [0.0]) - 0.02) * 20.0) / 20.0
    y_max = math.ceil((max(bss_values + [0.0]) + 0.02) * 20.0) / 20.0
    option: Dict[str, Any] = {
        "grid": {"left": 52, "right": 30, "top": 34, "bottom": 42, "containLabel": False},
        "tooltip": {"trigger": "item"},
        "xAxis": {
            "type": "log",
            "name": "mean latency per tick (ms, log scale)",
            "nameLocation": "middle",
            "nameGap": 28,
            "min": 0.5,
            "max": 300,
            "axisLabel": {"formatter": "{value}"},
        },
        "yAxis": {
            "type": "value",
            "name": "Brier Skill Score (test)",
            "nameGap": 10,
            "nameTextStyle": {"align": "left"},
            "min": round(y_min, 3),
            "max": round(y_max, 3),
            "splitNumber": 4,
            "axisLabel": {"formatter": "{value}"},
        },
        "series": series,
    }
    off_bss = points["thinking_off"][1]
    on_bss = points["thinking_on"][1]
    hyb_bss = points["hybrid"][1]
    capture = metrics["gate"]["gain_capture"]["test"]
    ratio = capture.get("capture_ratio")
    if ratio is not None and ratio > 0:
        capture_txt = "captures %.1f%% of the pooled ON Brier gain" % (100.0 * ratio)
    elif ratio is not None:
        capture_txt = "captures none of the pooled ON Brier gain (hybrid Brier is above OFF)"
    else:
        capture_txt = "captures no ON gain because Thinking ON does not beat OFF on validation"
    takeaway = (
        "Offline demo: Thinking ON changes test BSS from %s to %s, but the adaptive gate routes "
        "%.1f%% of ticks to ON and %s."
        % (
            _fmt_signed(off_bss),
            _fmt_signed(on_bss),
            round(100.0 * float(metrics["gate"]["test"]["routed_share"]), 1),
            capture_txt,
        )
    )
    render_kwargs: Dict[str, Any] = {
        "title": "Door 08 · Thinking OFF vs ON Pareto frontier",
        "subtitle": (
            "Offline-demo surrogates · test split (%d rows) · BSS vs mean latency (log ms)" % rows_plotted
        ),
        "takeaway": takeaway,
        "source": DATASET_REL,
        "rows": rows_plotted,
        "metric": "Brier Skill Score (test) · mean latency per tick (ms)",
        "legend": legend,
    }
    return option, render_kwargs


def build_delta_option(metrics: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return (echarts option, render kwargs) for the per-horizon Δ Brier chart."""
    by_horizon = metrics["metrics"]["by_horizon"]["test"]
    keys = ["0dte", "short_swing", "swing"]
    labels = ["0dte", "short_swing", "swing"]
    rows_plotted = int(metrics["metrics"]["pooled"]["test"]["thinking_off"]["n_rows"])
    delta_on = [float(by_horizon[k]["delta_brier_positive_better"]["thinking_on"]) for k in keys]
    delta_hyb = [float(by_horizon[k]["delta_brier_positive_better"]["hybrid"]) for k in keys]
    def _bar_data(values: List[float], color: str) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        for value in values:
            if abs(value) < 5e-7:
                items.append({"value": 0.0, "label": {"show": False}})
            else:
                items.append(
                    {
                        "value": round(float(value), 6),
                        "label": {
                            "show": True,
                            "position": "top" if value >= 0 else "bottom",
                            "formatter": _fmt_signed(value),
                            "color": color,
                            "fontSize": 8,
                            "fontFamily": "ui-monospace, Menlo, monospace",
                        },
                    }
                )
        return items

    series: List[Dict[str, Any]] = [
        {
            "name": "Thinking ON vs OFF · offline demo",
            "type": "bar",
            "data": _bar_data(delta_on, KC_TOKENS["cyan"]),
            "barMaxWidth": 10,
            "barGap": "25%",
            "itemStyle": {"color": _rgba(KC_TOKENS["cyan"], 0.62)},
            "emphasis": {"itemStyle": {"color": KC_TOKENS["cyan"]}},
        },
        {
            "name": "Adaptive KC Hybrid vs OFF · offline demo",
            "type": "bar",
            "data": _bar_data(delta_hyb, KC_TOKENS["green"]),
            "barMaxWidth": 10,
            "itemStyle": {"color": _rgba(KC_TOKENS["green"], 0.62)},
            "emphasis": {"itemStyle": {"color": KC_TOKENS["green"]}},
        },
        {
            "name": "zero line",
            "type": "bar",
            "data": [],
            "silent": True,
            "markLine": {
                "silent": True,
                "symbol": "none",
                "animation": False,
                "data": [
                    {
                        "yAxis": 0,
                        "lineStyle": {"color": KC_TOKENS["gold"], "type": "dashed", "width": 1.2},
                        "label": {
                            "show": True,
                            "formatter": "ZERO DELTA 0.00",
                            "position": "insideEndTop",
                            "color": KC_TOKENS["gold"],
                            "fontSize": 8,
                            "fontFamily": "ui-monospace, Menlo, monospace",
                        },
                    }
                ],
            },
        },
    ]
    all_values = delta_on + delta_hyb + [0.0]
    y_min = math.floor((min(all_values) - 0.01) * 100.0) / 100.0
    y_max = math.ceil((max(all_values) + 0.02) * 100.0) / 100.0
    option: Dict[str, Any] = {
        "grid": {"left": 52, "right": 30, "top": 34, "bottom": 34, "containLabel": False},
        "tooltip": {"trigger": "axis"},
        "xAxis": {"type": "category", "data": labels, "axisLabel": {"interval": 0}},
        "yAxis": {
            "type": "value",
            "name": "Delta Brier (OFF - model, + = better)",
            "nameGap": 10,
            "nameTextStyle": {"align": "left"},
            "min": round(y_min, 3),
            "max": round(y_max, 3),
            "splitNumber": 4,
        },
        "series": series,
    }
    legend = [
        {"name": "Thinking ON vs OFF · offline demo", "color": KC_TOKENS["cyan"], "kind": "bar"},
        {"name": "Adaptive KC Hybrid vs OFF · offline demo", "color": KC_TOKENS["green"], "kind": "bar"},
        {"name": "Zero delta (no change)", "color": KC_TOKENS["gold"], "kind": "dash"},
    ]
    best_on = max(range(len(keys)), key=lambda i: delta_on[i])
    worst_on = min(range(len(keys)), key=lambda i: delta_on[i])
    takeaway = (
        "Offline demo: Thinking ON lowers test Brier most in %s (%s) and least in %s (%s), "
        "while the 0dte-only gate leaves swing and short_swing on the OFF path."
        % (keys[best_on], _fmt_signed(delta_on[best_on]), keys[worst_on], _fmt_signed(delta_on[worst_on]))
    )
    render_kwargs: Dict[str, Any] = {
        "title": "Door 08 · Brier improvement by horizon",
        "subtitle": (
            "Offline-demo · test split (%d rows) · Delta Brier = OFF - model (+ = better)" % rows_plotted
        ),
        "takeaway": takeaway,
        "source": DATASET_REL,
        "rows": rows_plotted,
        "metric": "Delta Brier (test, by horizon)",
        "legend": legend,
    }
    return option, render_kwargs


def render_charts(metrics_path: Path = DEFAULT_METRICS_PATH, out_dir: Path = RESULTS_DIR) -> Dict[str, str]:
    """Render both charts as deterministic 2x Retina PNGs + interactive HTML."""
    metrics_path = Path(metrics_path)
    if not metrics_path.is_file():
        raise FileNotFoundError(
            "Missing %s — run `python3 door-08-tabpfn4-thinking/src/benchmark_thinking.py --offline-demo` first."
            % metrics_path
        )
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if metrics.get("meta", {}).get("execution_mode") != "offline_demo":
        raise ValueError("plot_pareto.py expects offline_demo metrics.json")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: Dict[str, str] = {}

    pareto_option, pareto_kwargs = build_pareto_option(metrics)
    pareto_png = out_dir / "pareto_thinking_tradeoff.png"
    pareto_html = out_dir / "pareto_thinking_tradeoff.html"
    render_kc_chart(
        pareto_option,
        out_png=str(pareto_png),
        out_html=str(pareto_html),
        **pareto_kwargs,
    )
    outputs["pareto_png"] = str(pareto_png)
    outputs["pareto_html"] = str(pareto_html)

    delta_option, delta_kwargs = build_delta_option(metrics)
    delta_png = out_dir / "regime_thinking_delta.png"
    delta_html = out_dir / "regime_thinking_delta.html"
    render_kc_chart(
        delta_option,
        out_png=str(delta_png),
        out_html=str(delta_html),
        **delta_kwargs,
    )
    outputs["delta_png"] = str(delta_png)
    outputs["delta_html"] = str(delta_html)
    return outputs


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Render Door 08 KC Terminal ECharts from metrics.json.")
    parser.add_argument("--metrics", default=str(DEFAULT_METRICS_PATH), help="Path to metrics.json.")
    parser.add_argument("--out-dir", default=str(RESULTS_DIR), help="Directory for PNG + HTML outputs.")
    parser.add_argument("--quiet", action="store_true", help="Suppress output.")
    args = parser.parse_args(argv)
    outputs = render_charts(Path(args.metrics), Path(args.out_dir))
    if not args.quiet:
        for key in ("pareto_png", "pareto_html", "delta_png", "delta_html"):
            print("[door08] %-11s %s" % (key, outputs[key]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
