#!/usr/bin/env python3
"""Door 08 — KC Orderflow Terminal ECharts for the Thinking benchmark.

Reads ``results/metrics.json`` (predictive metrics; wall-clock-free) and
``results/timing.json`` (measured live wall-clock timings) and renders two
deterministic KC Terminal Cards via ``shared/kc_echarts_renderer.py``:

1. ``results/pareto_thinking_tradeoff.png`` + ``.html``
   Test Brier Skill Score vs mean live wall-clock ms per scored test tick
   (log scale), with the adaptive KC hybrid gate and the 200 ms latency budget.
2. ``results/regime_thinking_delta.png`` + ``.html``
   Test Brier improvement (OFF − model, positive = better) split by horizon.

Charts are deterministic given the two results JSON files.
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
DEFAULT_TIMING_PATH = RESULTS_DIR / "timing.json"


def _rgba(hex_color: str, alpha: float) -> str:
    value = str(hex_color).lstrip("#")
    r, g, b = (int(value[i : i + 2], 16) for i in (0, 2, 4))
    return "rgba(%d,%d,%d,%.3g)" % (r, g, b, float(alpha))


def _fmt_signed(value: float, digits: int = 3) -> str:
    return ("%+." + str(digits) + "f") % float(value)


def _mode_info(metrics: Dict[str, Any]) -> Dict[str, Any]:
    meta = metrics.get("meta", {})
    live = bool(meta.get("live_tabpfn_used")) and meta.get("execution_mode") == "live"
    if live:
        effort = meta.get("thinking_effort_selected") or "micro"
        return {
            "live": True,
            "mode_label": "Live TabPFN-4 API",
            "off_label": "Thinking OFF · live API",
            "on_label": "Thinking ON (%s) · live API" % effort,
            "hybrid_label": "Adaptive KC Hybrid · live API",
            "on_delta_label": "Thinking ON vs OFF · live API",
            "hybrid_delta_label": "Adaptive KC Hybrid vs OFF · live API",
            "subtitle_prefix": "Live TabPFN-4 API",
            "effort": effort,
        }
    return {
        "live": False,
        "mode_label": "Offline-demo surrogates",
        "off_label": "Thinking OFF · offline demo",
        "on_label": "Thinking ON · offline demo",
        "hybrid_label": "Adaptive KC Hybrid · offline demo",
        "on_delta_label": "Thinking ON vs OFF · offline demo",
        "hybrid_delta_label": "Adaptive KC Hybrid vs OFF · offline demo",
        "subtitle_prefix": "Offline-demo surrogates",
        "effort": None,
    }


def _pareto_x(timing: Dict[str, Any]) -> Dict[str, float]:
    """Return per-variant mean wall-clock ms per test tick from timing.json."""
    source = timing.get("pareto_x", {})
    out: Dict[str, float] = {}
    for variant in ("thinking_off", "thinking_on", "hybrid"):
        entry = source.get(variant)
        if not isinstance(entry, dict) or entry.get("wall_ms_per_test_row") is None:
            raise ValueError(
                "timing.json is missing pareto_x.%s.wall_ms_per_test_row (run --live first)."
                % variant
            )
        value = float(entry["wall_ms_per_test_row"])
        if not math.isfinite(value) or value <= 0:
            raise ValueError("non-positive wall_ms_per_test_row for %s" % variant)
        out[variant] = value
    return out


def build_pareto_option(
    metrics: Dict[str, Any], timing: Dict[str, Any]
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return (echarts option, render kwargs) for the Pareto / latency chart."""
    pooled = metrics["metrics"]["pooled"]["test"]
    rows_plotted = int(pooled["thinking_off"]["n_rows"])
    mode = _mode_info(metrics)
    x_values = _pareto_x(timing)
    variants = [
        ("thinking_off", mode["off_label"], KC_TOKENS["cyan"], "OFF"),
        ("thinking_on", mode["on_label"], KC_TOKENS["green"], "ON"),
        ("hybrid", mode["hybrid_label"], KC_TOKENS["blue"], "HYB"),
    ]
    series: List[Dict[str, Any]] = []
    points: Dict[str, Tuple[float, float]] = {}
    for key, label, color, _short in variants:
        x = float(x_values[key])
        y = float(pooled[key]["bss"])
        points[key] = (x, y)
        series.append(
            {
                "name": label,
                "type": "scatter",
                "symbol": "diamond" if key == "hybrid" else "circle",
                "symbolSize": 14 if key == "hybrid" else 12,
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
                "z": 6 if key == "hybrid" else 5,
            }
        )
    # When the gate routes no horizon (hybrid == OFF), separate the two labels.
    off_xy, hyb_xy = points["thinking_off"], points["hybrid"]
    if abs(off_xy[0] - hyb_xy[0]) < 1e-6 and abs(off_xy[1] - hyb_xy[1]) < 1e-6:
        series[2]["label"]["position"] = "bottom"
        series[2]["label"]["distance"] = 12
        series[2]["itemStyle"]["borderColor"] = KC_TOKENS["blue"]
        series[2]["itemStyle"]["borderWidth"] = 2
        series[2]["itemStyle"]["color"] = KC_TOKENS["bg"]
    x_min_data = min(points.values(), key=lambda p: p[0])[0]
    x_max_data = max(points.values(), key=lambda p: p[0])[0]
    x_lo = 10.0 ** math.floor(math.log10(max(min(x_min_data * 0.65, 0.1), 0.01)))
    x_hi = 10.0 ** math.ceil(math.log10(max(x_max_data * 1.5, 200.0 * 1.5)))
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
        {"name": mode["off_label"], "color": KC_TOKENS["cyan"], "kind": "dot"},
        {"name": mode["on_label"], "color": KC_TOKENS["green"], "kind": "dot"},
        {"name": mode["hybrid_label"], "color": KC_TOKENS["blue"], "kind": "dot"},
        {"name": "Live latency budget 200 ms", "color": KC_TOKENS["gold"], "kind": "dash"},
    ]
    bss_values = [p[1] for p in points.values()]
    y_min = math.floor((min(bss_values + [-0.02]) - 0.01) * 20.0) / 20.0
    y_max = math.ceil((max(bss_values + [0.02]) + 0.01) * 20.0) / 20.0
    if y_max - y_min < 0.05:
        y_max = y_min + 0.05
    option: Dict[str, Any] = {
        "grid": {"left": 56, "right": 30, "top": 38, "bottom": 44, "containLabel": False},
        "tooltip": {"trigger": "item"},
        "xAxis": {
            "type": "log",
            "name": "mean live wall-clock ms per test tick (log)",
            "nameLocation": "middle",
            "nameGap": 28,
            "min": x_lo,
            "max": x_hi,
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
    capture = metrics["gate"]["gain_capture"]["test"]
    ratio = capture.get("capture_ratio")
    enabled = metrics["gate"]["policy"]["enabled_horizons"]
    if ratio is not None and ratio > 0:
        capture_txt = "captures %.1f%% of the pooled ON Brier gain" % (100.0 * ratio)
    elif ratio is not None:
        capture_txt = "captures none of the pooled ON Brier gain (hybrid Brier is above OFF)"
    else:
        capture_txt = "captures no ON gain because Thinking ON does not beat OFF on validation"
    takeaway = (
        "%s: Thinking ON changes test BSS from %s to %s; the validation-derived gate "
        "(enabled horizons: %s) routes %.1f%% of test ticks to ON and %s."
        % (
            mode["mode_label"],
            _fmt_signed(off_bss),
            _fmt_signed(on_bss),
            ", ".join(str(h) for h in enabled) if enabled else "none",
            round(100.0 * float(metrics["gate"]["test"]["routed_share"]), 1),
            capture_txt,
        )
    )
    render_kwargs: Dict[str, Any] = {
        "title": "Door 08 · Thinking OFF vs ON Pareto frontier",
        "subtitle": (
            "%s · test n=%d · BSS vs mean wall-clock ms/tick (log)"
            % (mode["subtitle_prefix"], rows_plotted)
        ),
        "takeaway": takeaway,
        "source": DATASET_REL,
        "rows": rows_plotted,
        "metric": "Brier Skill Score (test) · live wall-clock ms per test tick",
        "legend": legend,
    }
    return option, render_kwargs


def build_delta_option(metrics: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return (echarts option, render kwargs) for the per-horizon Δ Brier chart."""
    mode = _mode_info(metrics)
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
            "name": mode["on_delta_label"],
            "type": "bar",
            "data": _bar_data(delta_on, KC_TOKENS["green"]),
            "barMaxWidth": 10,
            "barGap": "25%",
            "itemStyle": {"color": _rgba(KC_TOKENS["green"], 0.62)},
            "emphasis": {"itemStyle": {"color": KC_TOKENS["green"]}},
        },
        {
            "name": mode["hybrid_delta_label"],
            "type": "bar",
            "data": _bar_data(delta_hyb, KC_TOKENS["blue"]),
            "barMaxWidth": 10,
            "itemStyle": {"color": _rgba(KC_TOKENS["blue"], 0.62)},
            "emphasis": {"itemStyle": {"color": KC_TOKENS["blue"]}},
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
    # Use clean 0.1-step bounds so axis ticks never collide and bar labels have room.
    y_min = math.floor((min(all_values) - 0.03) * 10.0) / 10.0
    y_max = math.ceil((max(all_values) + 0.02) * 10.0) / 10.0
    if y_max - y_min < 0.2:
        y_max = round(y_min + 0.2, 1)
    span = y_max - y_min
    tick_interval = 0.1 if span <= 0.6 else (0.2 if span <= 1.2 else 0.25)
    option: Dict[str, Any] = {
        "grid": {"left": 56, "right": 30, "top": 38, "bottom": 34, "containLabel": False},
        "tooltip": {"trigger": "axis"},
        "xAxis": {"type": "category", "data": labels, "axisLabel": {"interval": 0}},
        "yAxis": {
            "type": "value",
            "name": "Delta Brier (OFF - model, + = better)",
            "nameGap": 10,
            "nameTextStyle": {"align": "left"},
            "min": round(y_min, 3),
            "max": round(y_max, 3),
            "interval": tick_interval,
            "splitNumber": 4,
        },
        "series": series,
    }
    legend = [
        {"name": mode["on_delta_label"], "color": KC_TOKENS["green"], "kind": "bar"},
        {"name": mode["hybrid_delta_label"], "color": KC_TOKENS["blue"], "kind": "bar"},
        {"name": "Zero delta (no change)", "color": KC_TOKENS["gold"], "kind": "dash"},
    ]
    best_on = max(range(len(keys)), key=lambda i: delta_on[i])
    worst_on = min(range(len(keys)), key=lambda i: delta_on[i])
    enabled = metrics["gate"]["policy"]["enabled_horizons"]
    takeaway = (
        "%s: Thinking ON lowers test Brier most in %s (%s) and least in %s (%s); the "
        "validation-selected gate enables %s."
        % (
            mode["mode_label"],
            keys[best_on],
            _fmt_signed(delta_on[best_on]),
            keys[worst_on],
            _fmt_signed(delta_on[worst_on]),
            ", ".join(str(h) for h in enabled) if enabled else "no horizon (all OFF)",
        )
    )
    render_kwargs: Dict[str, Any] = {
        "title": "Door 08 · Brier improvement by horizon",
        "subtitle": (
            "%s · test n=%d · Delta Brier = OFF - model (+ = better)"
            % (mode["subtitle_prefix"], rows_plotted)
        ),
        "takeaway": takeaway,
        "source": DATASET_REL,
        "rows": rows_plotted,
        "metric": "Delta Brier (test, by horizon)",
        "legend": legend,
    }
    return option, render_kwargs


def render_charts(
    metrics_path: Path = DEFAULT_METRICS_PATH,
    out_dir: Path = RESULTS_DIR,
    timing_path: Path = DEFAULT_TIMING_PATH,
) -> Dict[str, str]:
    """Render both charts as deterministic 2x Retina PNGs + interactive HTML."""
    metrics_path = Path(metrics_path)
    timing_path = Path(timing_path)
    if not metrics_path.is_file():
        raise FileNotFoundError(
            "Missing %s — run `python3 door-08-tabpfn4-thinking/src/benchmark_thinking.py --live` first."
            % metrics_path
        )
    if not timing_path.is_file():
        raise FileNotFoundError(
            "Missing %s — the Pareto x-axis uses measured live wall-clock timings kept "
            "outside metrics.json. Run --live first." % timing_path
        )
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    timing = json.loads(timing_path.read_text(encoding="utf-8"))
    mode = metrics.get("meta", {}).get("execution_mode")
    if mode not in ("live", "offline_demo"):
        raise ValueError("unexpected execution_mode in metrics.json: %r" % (mode,))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: Dict[str, str] = {}

    pareto_option, pareto_kwargs = build_pareto_option(metrics, timing)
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
    parser = argparse.ArgumentParser(description="Render Door 08 KC Terminal ECharts from metrics.json + timing.json.")
    parser.add_argument("--metrics", default=str(DEFAULT_METRICS_PATH), help="Path to metrics.json.")
    parser.add_argument("--timing", default=str(DEFAULT_TIMING_PATH), help="Path to timing.json.")
    parser.add_argument("--out-dir", default=str(RESULTS_DIR), help="Directory for PNG + HTML outputs.")
    parser.add_argument("--quiet", action="store_true", help="Suppress output.")
    args = parser.parse_args(argv)
    outputs = render_charts(Path(args.metrics), Path(args.out_dir), Path(args.timing))
    if not args.quiet:
        for key in ("pareto_png", "pareto_html", "delta_png", "delta_html"):
            print("[door08] %-11s %s" % (key, outputs[key]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
