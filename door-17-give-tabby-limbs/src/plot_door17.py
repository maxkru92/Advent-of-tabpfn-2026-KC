#!/usr/bin/env python3
"""Door 17 — KC Orderflow Terminal ECharts for quadruped surface adaptation.

Reads deterministic ``results/metrics.json`` and separate wall-clock
``results/timing.json`` (live mode) and renders two 2x Retina cards through
``shared/kc_echarts_renderer.render_kc_chart``:

1. ``results/sim_surface_adaptation.png`` + ``.html``
   Survival steps (bars) and fall rate % (line, right axis) across all six arms
   including the leaky-future TRAP, with a gold dashed 90-step target threshold.

2. ``results/fall_warning_calibration.png`` + ``.html``
   0.5 s-ahead fall-warning calibration (Brier / BSS / ECE-10, TabPFN-4 vs
   train-prevalence climatology) plus cold ``fit_with_cache`` fit vs warm
   cached predict-step latency.

Charts are deterministic given the two results JSON files. No timestamps.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SRC_DIR = Path(__file__).resolve().parent
DOOR_DIR = SRC_DIR.parent
REPO_ROOT = DOOR_DIR.parent
for _path in (str(SRC_DIR), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from shared.kc_echarts_renderer import KC_TOKENS, render_kc_chart  # noqa: E402

DEFAULT_METRICS_PATH = DOOR_DIR / "results" / "metrics.json"
DEFAULT_TIMING_PATH = DOOR_DIR / "results" / "timing.json"
DEFAULT_RESULTS_DIR = DOOR_DIR / "results"

ARM_ORDER = (
    "unadapted_mlp",
    "ridge_baseline",
    "tabpfn4_zero_shot",
    "tabpfn4_few_shot",
    "tabpfn4_gated",
    "leaky_future_trap",
)
TARGET_STEPS = 90.0
ARM_LEGEND = (
    ("unadapted_mlp", "Unadapted MLP", "muted"),
    ("ridge_baseline", "Ridge baseline", "blue"),
    ("tabpfn4_zero_shot", "TabPFN-4 zero-shot", "violet"),
    ("tabpfn4_few_shot", "TabPFN-4 few-shot", "cyan"),
    ("tabpfn4_gated", "TabPFN-4 + gate", "green"),
    ("leaky_future_trap", "Leaky TRAP (excluded)", "red"),
)
ARM_X_LABELS = (
    "Unadapted\nMLP",
    "Ridge\nbaseline",
    "TabPFN-4\nzero-shot",
    "TabPFN-4\nfew-shot",
    "TabPFN-4\n+ gate",
    "Leaky TRAP\nexcluded",
)


def _rgba(hex_color: str, alpha: float) -> str:
    value = str(hex_color).lstrip("#")
    r, g, b = (int(value[i : i + 2], 16) for i in (0, 2, 4))
    return "rgba(%d,%d,%d,%.3g)" % (r, g, b, float(alpha))


def _assert_card_text(title: str, subtitle: str) -> None:
    if not title or len(title) > 50:
        raise ValueError("chart title must be 1..50 characters, got %d" % len(title))
    if len(subtitle) > 85:
        raise ValueError("chart subtitle must be <= 85 characters, got %d" % len(subtitle))


def _mode_label(metrics: Dict[str, Any]) -> str:
    meta = metrics.get("meta", {})
    if str(meta.get("mode")) == "live":
        return "live" if bool(meta.get("verified_live")) else "live (unverified)"
    return "offline demo"


def build_surface_option(metrics: Dict[str, Any]) -> Dict[str, Any]:
    arms = metrics["arms"]
    colors = [KC_TOKENS[token] for _key, _label, token in ARM_LEGEND]
    steps = [float(arms[key]["control"]["mean_survival_steps"]) for key in ARM_ORDER]
    fall = [float(arms[key]["control"]["fall_rate_pct"]) for key in ARM_ORDER]
    bar_data = []
    for i, value in enumerate(steps):
        item: Dict[str, Any] = {
            "value": round(value, 2),
            "itemStyle": {"color": _rgba(colors[i], 0.62)},
        }
        if ARM_ORDER[i] == "leaky_future_trap":
            item["itemStyle"]["borderColor"] = KC_TOKENS["red"]
            item["itemStyle"]["borderWidth"] = 1
        bar_data.append(item)
    option: Dict[str, Any] = {
        "grid": {"left": 56, "right": 62, "top": 40, "bottom": 48, "containLabel": False},
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow", "shadowStyle": {"color": "rgba(0,229,255,0.05)"}},
        },
        "xAxis": {
            "type": "category",
            "data": list(ARM_X_LABELS),
            "axisLabel": {"interval": 0, "fontSize": 8, "lineHeight": 11},
        },
        "yAxis": [
            {
                "type": "value",
                "name": "Survival steps",
                "nameLocation": "middle",
                "nameRotate": 90,
                "nameGap": 36,
                "min": 0,
                "max": 100,
                "interval": 20,
            },
            {
                "type": "value",
                "name": "Fall rate %",
                "nameLocation": "middle",
                "nameRotate": 90,
                "nameGap": 40,
                "position": "right",
                "min": 0,
                "max": 100,
                "interval": 25,
                "splitLine": {"show": False},
                "axisLine": {"show": True, "lineStyle": {"color": _rgba(KC_TOKENS["amber"], 0.35)}},
                "axisLabel": {"color": _rgba(KC_TOKENS["amber"], 0.9), "formatter": "{value}%"},
                "nameTextStyle": {"color": _rgba(KC_TOKENS["amber"], 0.9)},
            },
        ],
        "series": [
            {
                "name": "Survival steps (test mean)",
                "type": "bar",
                "yAxisIndex": 0,
                "data": bar_data,
                "barMaxWidth": 26,
                "label": {
                    "show": True,
                    "position": "top",
                    "fontSize": 8,
                    "fontFamily": "ui-monospace, Menlo, monospace",
                    "color": KC_TOKENS["text"],
                    "formatter": "{c}",
                },
                "markLine": {
                    "silent": True,
                    "symbol": "none",
                    "animation": False,
                    "data": [
                        {
                            "yAxis": TARGET_STEPS,
                            "lineStyle": {"color": KC_TOKENS["gold"], "type": "dashed", "width": 1.2},
                            "label": {
                                "show": True,
                                "formatter": "TARGET %.0f STEPS" % TARGET_STEPS,
                                "color": KC_TOKENS["gold"],
                                "fontSize": 8,
                                "fontFamily": "ui-monospace, Menlo, monospace",
                                "position": "insideStartTop",
                            },
                        }
                    ],
                },
            },
            {
                "name": "Fall rate % (right)",
                "type": "line",
                "yAxisIndex": 1,
                "data": [round(value, 2) for value in fall],
                "symbol": "diamond",
                "symbolSize": 7,
                "lineStyle": {"color": KC_TOKENS["amber"], "width": 1.8},
                "itemStyle": {"color": KC_TOKENS["amber"]},
                "label": {
                    "show": True,
                    "position": "top",
                    "distance": 6,
                    "fontSize": 8,
                    "fontFamily": "ui-monospace, Menlo, monospace",
                    "color": _rgba(KC_TOKENS["amber"], 0.95),
                    "formatter": "{c}%",
                },
                "z": 6,
            },
        ],
    }
    return option


def build_warning_option(
    metrics: Dict[str, Any], timing: Dict[str, Any]
) -> Dict[str, Any]:
    warning = metrics["warning"]
    climatology = warning.get("climatology", {})
    ref_rate = float(warning.get("climatology_positive_rate", 0.0))
    brier_ref = float(warning.get("brier_climatology", climatology.get("brier", 0.0)))
    ece_ref = float(climatology.get("ece_10", 0.0))
    brier = float(warning["brier"])
    bss = float(warning["bss"])
    ece = float(warning["ece_10"])
    headline = timing.get("headline", {})
    cold_s = float(headline.get("cold_fit_seconds", timing.get("cold_fit_seconds", 0.0)))
    warm_ms = headline.get("warm_predict_step_ms", timing.get("warm_predict_step_ms_mean", 0.0))
    warm_ms_f = float(warm_ms) if warm_ms is not None else 0.0
    warm_s = warm_ms_f / 1000.0
    if not all(math.isfinite(v) for v in (brier, bss, ece, cold_s, warm_s)):
        raise ValueError("non-finite warning or timing value in chart inputs")
    if cold_s <= 0 or warm_s <= 0:
        raise ValueError("timing.json must contain positive cold fit and warm predict-step latency")
    left_max_raw = max(brier, max(bss, 0.0), ece, brier_ref, max(ece_ref, 0.0))
    left_min = min(0.0, bss, float(climatology.get("bss", 0.0)))
    y_max = max(0.5, math.ceil((left_max_raw * 1.32) * 10.0) / 10.0)
    y_min = min(0.0, math.floor((left_min * 1.25) * 10.0) / 10.0)
    lat_max = max(1.0, math.ceil(max(cold_s, warm_s) * 1.25 * 2.0) / 2.0)
    warm_label = "WARM %.0f ms" % warm_ms_f
    cold_label = "COLD %.2f s" % cold_s

    option: Dict[str, Any] = {
        "grid": [
            {"left": 48, "right": "53%", "top": 40, "bottom": 44, "containLabel": False},
            {"left": "58%", "right": 26, "top": 40, "bottom": 44, "containLabel": False},
        ],
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow", "shadowStyle": {"color": "rgba(0,229,255,0.05)"}},
        },
        "xAxis": [
            {
                "type": "category",
                "gridIndex": 0,
                "data": ["Brier", "BSS", "ECE-10"],
                "axisLabel": {"interval": 0, "fontSize": 8},
            },
            {
                "type": "category",
                "gridIndex": 1,
                "data": ["Cold fit", "Warm step"],
                "axisLabel": {"interval": 0, "fontSize": 8},
            },
        ],
        "yAxis": [
            {
                "type": "value",
                "gridIndex": 0,
                "name": "Score",
                "nameGap": 8,
                "nameTextStyle": {"align": "left"},
                "min": y_min,
                "max": y_max,
                "splitNumber": 4,
            },
            {
                "type": "value",
                "gridIndex": 1,
                "name": "Seconds",
                "nameGap": 8,
                "nameTextStyle": {"align": "left"},
                "min": 0,
                "max": round(lat_max, 2),
                "splitNumber": 4,
            },
        ],
        "series": [
            {
                "name": "Calibration · TabPFN-4 warning",
                "type": "bar",
                "xAxisIndex": 0,
                "yAxisIndex": 0,
                "data": [
                    {"value": round(brier, 4), "itemStyle": {"color": _rgba(KC_TOKENS["cyan"], 0.68)}},
                    {"value": round(bss, 4), "itemStyle": {"color": _rgba(KC_TOKENS["cyan"], 0.68)}},
                    {"value": round(ece, 4), "itemStyle": {"color": _rgba(KC_TOKENS["cyan"], 0.68)}},
                ],
                "barMaxWidth": 12,
                "barGap": "55%",
                "label": {
                    "show": True,
                    "position": "top",
                    "distance": 3,
                    "offset": [-7, 0],
                    "fontSize": 7,
                    "fontFamily": "ui-monospace, Menlo, monospace",
                    "color": KC_TOKENS["text"],
                    "formatter": "{c}",
                },
                "markLine": {
                    "silent": True,
                    "symbol": "none",
                    "animation": False,
                    "data": [
                        {
                            "yAxis": 0,
                            "lineStyle": {"color": KC_TOKENS["gold"], "type": "dashed", "width": 1.2},
                            "label": {
                                "show": False,
                                "formatter": "ZERO SKILL BSS 0.00",
                            },
                        }
                    ],
                },
            },
            {
                "name": "Calibration · Climatology",
                "type": "bar",
                "xAxisIndex": 0,
                "yAxisIndex": 0,
                "data": [
                    {"value": round(brier_ref, 4), "itemStyle": {"color": _rgba(KC_TOKENS["muted"], 0.62)}},
                    {"value": 0.0, "itemStyle": {"color": _rgba(KC_TOKENS["muted"], 0.62)}},
                    {"value": round(ece_ref, 4), "itemStyle": {"color": _rgba(KC_TOKENS["muted"], 0.62)}},
                ],
                "barMaxWidth": 12,
                "label": {
                    "show": True,
                    "position": "top",
                    "distance": 3,
                    "offset": [7, 0],
                    "fontSize": 7,
                    "fontFamily": "ui-monospace, Menlo, monospace",
                    "color": _rgba(KC_TOKENS["text"], 0.75),
                    "formatter": "{c}",
                },
            },
            {
                "name": "Latency (seconds)",
                "type": "bar",
                "xAxisIndex": 1,
                "yAxisIndex": 1,
                "data": [
                    {
                        "value": round(cold_s, 4),
                        "itemStyle": {"color": _rgba(KC_TOKENS["violet"], 0.68)},
                        "label": {"formatter": cold_label},
                    },
                    {
                        "value": round(warm_s, 4),
                        "itemStyle": {"color": _rgba(KC_TOKENS["green"], 0.68)},
                        "label": {"formatter": warm_label},
                    },
                ],
                "barMaxWidth": 30,
                "label": {
                    "show": True,
                    "position": "top",
                    "fontSize": 8,
                    "fontFamily": "ui-monospace, Menlo, monospace",
                    "color": KC_TOKENS["text"],
                },
            },
        ],
    }
    return option


def render_charts(
    metrics: Optional[Dict[str, Any]] = None,
    timing: Optional[Dict[str, Any]] = None,
    out_dir: Optional[Path] = None,
    metrics_path: Optional[Path] = None,
    timing_path: Optional[Path] = None,
) -> Dict[str, Any]:
    if metrics is None:
        source = Path(metrics_path) if metrics_path is not None else DEFAULT_METRICS_PATH
        metrics = json.loads(source.read_text(encoding="utf-8"))
    if timing is None:
        source_t = Path(timing_path) if timing_path is not None else DEFAULT_TIMING_PATH
        timing = json.loads(source_t.read_text(encoding="utf-8"))
    target_dir = Path(out_dir) if out_dir is not None else DEFAULT_RESULTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    arms = metrics["arms"]
    mode = _mode_label(metrics)
    rows = int(metrics.get("meta", {}).get("test_rows", 1181))
    winner_key = metrics.get("decision", {}).get("winner", "tabpfn4_gated")
    winner_ctrl = arms[winner_key]["control"]
    leaky_ctrl = arms["leaky_future_trap"]["control"]
    ridge_ctrl = arms["ridge_baseline"]["control"]
    warning = metrics["warning"]
    timing_head = timing.get("headline", {})

    # -------- Chart 1: surface adaptation --------
    title1 = "Door 17 · Sim Surface Adaptation"
    mode_tag = {
        "live": "verified live",
        "live (unverified)": "live (unverified)",
    }.get(mode, "offline demo")
    subtitle1 = "Held-out icy test · survival steps & fall rate %% · 6 arms · %s" % mode_tag
    _assert_card_text(title1, subtitle1)
    takeaway1 = (
        "%s winner %s: %.1f steps, %.1f%% falls; leaky TRAP hits %.1f steps via z_{t+5} and is excluded."
        % (
            {
                "live": "Verified-live",
                "live (unverified)": "Live (unverified)",
            }.get(mode, "Offline demo"),
            arms[winner_key]["short_label"],
            float(winner_ctrl["mean_survival_steps"]),
            float(winner_ctrl["fall_rate_pct"]),
            float(leaky_ctrl["mean_survival_steps"]),
        )
    )
    legend1 = [
        {"name": label, "color": KC_TOKENS[token], "kind": "bar"}
        for _key, label, token in ARM_LEGEND
    ] + [
        {"name": "Fall rate % (right)", "color": KC_TOKENS["amber"], "kind": "line"},
        {"name": "TARGET 90 STEPS", "color": KC_TOKENS["gold"], "kind": "dash"},
    ]
    result1 = render_kc_chart(
        build_surface_option(metrics),
        title=title1,
        subtitle=subtitle1,
        takeaway=takeaway1,
        source="door-17-give-tabby-limbs/results/metrics.json",
        rows=rows,
        metric="survival steps · fall rate %% (%s)" % mode_tag,
        out_png=target_dir / "sim_surface_adaptation.png",
        out_html=target_dir / "sim_surface_adaptation.html",
        legend=legend1,
    )

    # -------- Chart 2: fall warning calibration + cache latency --------
    title2 = "Door 17 · Fall Warning & Cache Latency"
    subtitle2 = "0.5 s warning · Brier / BSS / ECE-10 · cold fit vs warm cache step · %s" % mode_tag
    _assert_card_text(title2, subtitle2)
    cold_s = float(timing_head.get("cold_fit_seconds", timing.get("cold_fit_seconds", 0.0)))
    warm_ms = float(timing_head.get("warm_predict_step_ms", timing.get("warm_predict_step_ms_mean", 0.0)) or 0.0)
    takeaway2 = (
        "Calibrated 0.5 s fall warning: Brier %.3f / BSS %+.3f / ECE-10 %.3f; "
        "cold fit %.2f s, warm cached step %.0f ms (includes network + pacing, not real-time)."
        % (
            float(warning["brier"]),
            float(warning["bss"]),
            float(warning["ece_10"]),
            cold_s,
            warm_ms,
        )
    )
    legend2 = [
        {"name": "Calibration · TabPFN-4 warning", "color": KC_TOKENS["cyan"], "kind": "bar"},
        {"name": "Calibration · Climatology", "color": KC_TOKENS["muted"], "kind": "bar"},
        {"name": "Latency (seconds)", "color": KC_TOKENS["violet"], "kind": "bar"},
        {"name": "Warm cached step", "color": KC_TOKENS["green"], "kind": "bar"},
        {"name": "ZERO SKILL BSS 0.00", "color": KC_TOKENS["gold"], "kind": "dash"},
    ]
    result2 = render_kc_chart(
        build_warning_option(metrics, timing),
        title=title2,
        subtitle=subtitle2,
        takeaway=takeaway2,
        source="door-17-give-tabby-limbs/results/metrics.json + timing.json",
        rows=rows,
        metric="0.5 s fall warning · fit_with_cache latency (%s)" % mode_tag,
        out_png=target_dir / "fall_warning_calibration.png",
        out_html=target_dir / "fall_warning_calibration.html",
        legend=legend2,
    )
    return {
        "surface": result1,
        "warning": result2,
        "title_subtitle_lengths": {
            "sim_surface_adaptation": [len(title1), len(subtitle1)],
            "fall_warning_calibration": [len(title2), len(subtitle2)],
        },
        "takeaways": {"sim_surface_adaptation": takeaway1, "fall_warning_calibration": takeaway2},
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Render Door 17 KC ECharts (PNG + HTML).")
    parser.add_argument("--metrics", default=str(DEFAULT_METRICS_PATH))
    parser.add_argument("--timing", default=str(DEFAULT_TIMING_PATH))
    parser.add_argument("--out-dir", default=str(DEFAULT_RESULTS_DIR))
    args = parser.parse_args(argv)
    try:
        result = render_charts(
            metrics_path=Path(args.metrics),
            timing_path=Path(args.timing),
            out_dir=Path(args.out_dir),
        )
    except Exception as exc:
        print("[door17 plot] FAILED: %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        return 1
    for name in ("surface", "warning"):
        res = result[name]
        png = res.get("png_path") or res.get("out_png")
        print(
            "[door17] %s: %s (%s) + %s"
            % (
                name,
                png,
                res.get("png_size") or res.get("size"),
                res.get("html_path") or res.get("out_html"),
            )
        )
    print("[door17] title/subtitle lengths:", result["title_subtitle_lengths"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
