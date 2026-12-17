#!/usr/bin/env python3
"""Door 03b — render MDQO Gate-7 KC Terminal Cards.

Reads ``results/metrics.json`` (and the flat ``results/live_cache.npz`` for the
regime telemetry) and renders two 2x Retina charts (1400x820 px) plus
interactive HTML via ``render_kc_chart(...)`` from
``shared/kc_echarts_renderer.py``.

Chart 1: Gate-7 Veto & Uncertainty — PASS / VETO share and full-test BSS
         across the four control modes.
Chart 2: Regime State & Size Cap — P_win, entropy U and effective size cap
         across the 624 test bars with P1..P6 regime zones.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.kc_echarts_renderer import KC_TOKENS, render_kc_chart  # noqa: E402

DEFAULT_METRICS = DOOR_DIR / "results" / "metrics.json"
DEFAULT_CACHE = DOOR_DIR / "results" / "live_cache.npz"
CHART1_PNG = DOOR_DIR / "results" / "gate7_veto_and_uncertainty.png"
CHART1_HTML = DOOR_DIR / "results" / "gate7_veto_and_uncertainty.html"
CHART2_PNG = DOOR_DIR / "results" / "regime_state_size_cap.png"
CHART2_HTML = DOOR_DIR / "results" / "regime_state_size_cap.html"

MODE_ORDER = [
    "Unfiltered Raw Signals (No Gate 7)",
    "Point-Estimate Filter Only (P >= 0.58, no U)",
    "GBDT Meta-Labeling Gate (HistGradientBoosting)",
    "MDQO Gate-7 TabPFN-4 Live (P >= 0.58 & U <= 0.25 + P1..P6)",
]
SHORT_LABELS = ["Unfiltered", "Point-Est.", "GBDT Meta", "MDQO Gate-7"]
MDQO_KEY = MODE_ORDER[-1]

REGIME_COLORS = {
    "P1_REGIME_LOCKED": "red",
    "P2_REGIME_MACRO_ALARM": "amber",
    "P3_REGIME_FLIP_TRANSITION": "amber",
    "P4_REGIME_ACCEL_NEG": "red",
    "P5_REGIME_FLOW_PRESSURE": "amber",
    "P6_REGIME_GAMMA_CORRIDOR": "green",
}
REGIME_SHORT = {
    "P1_REGIME_LOCKED": "P1 LOCKED",
    "P2_REGIME_MACRO_ALARM": "P2 MACRO",
    "P3_REGIME_FLIP_TRANSITION": "P3 FLIP",
    "P4_REGIME_ACCEL_NEG": "P4 ACCEL-",
    "P5_REGIME_FLOW_PRESSURE": "P5 FLOW",
    "P6_REGIME_GAMMA_CORRIDOR": "P6 CORRIDOR",
}
REGIME_PHRASE = {
    "P1_REGIME_LOCKED": "P1 hard lock",
    "P2_REGIME_MACRO_ALARM": "P2 macro alarm",
    "P3_REGIME_FLIP_TRANSITION": "P3 flip transition",
    "P4_REGIME_ACCEL_NEG": "P4 accel-neg",
    "P5_REGIME_FLOW_PRESSURE": "P5 flow pressure",
    "P6_REGIME_GAMMA_CORRIDOR": "P6 gamma corridor",
}
REGIME_CAP_PCT = {
    "P1_REGIME_LOCKED": 0,
    "P2_REGIME_MACRO_ALARM": 50,
    "P3_REGIME_FLIP_TRANSITION": 50,
    "P4_REGIME_ACCEL_NEG": 0,
    "P5_REGIME_FLOW_PRESSURE": 50,
    "P6_REGIME_GAMMA_CORRIDOR": 100,
}


def _hex_rgba(color: str, alpha: float) -> str:
    raw = color.lstrip("#")
    r, g, b = int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)
    return "rgba(%d,%d,%d,%.3g)" % (r, g, b, alpha)


def _validate_copy(copy: Dict[str, str]) -> None:
    if len(copy["title"]) > 50:
        raise ValueError("chart title exceeds 50 characters: %r" % (copy["title"],))
    if len(copy["subtitle"]) > 85:
        raise ValueError("chart subtitle exceeds 85 characters: %r" % (copy["subtitle"],))
    if not str(copy["takeaway"]).strip():
        raise ValueError("takeaway is required")


def _resolve_cache_path(metrics_path: Optional[Path], metrics: Dict[str, Any], cache_path: Optional[Path]) -> Path:
    if cache_path is not None:
        return Path(cache_path)
    named = metrics.get("meta", {}).get("cache_file")
    if named and metrics_path is not None:
        candidate = Path(metrics_path).resolve().parent / str(named)
        if candidate.exists():
            return candidate
    if metrics.get("meta", {}).get("live_tabpfn_used", False):
        return DEFAULT_CACHE
    offline = DOOR_DIR / "results" / "live_cache_offline_demo.npz"
    return offline if offline.exists() else DEFAULT_CACHE


def build_chart1_option(metrics: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, str], List[Dict[str, str]]]:
    """Build Chart 1: PASS / VETO share + full-test BSS across four modes."""
    modes = metrics["modes"]
    pass_pct = [round(float(modes[m]["pass_rate"]) * 100.0, 2) for m in MODE_ORDER]
    veto_pct = [round(100.0 - float(modes[m]["pass_rate"]) * 100.0, 2) for m in MODE_ORDER]
    bss_vals = [round(float(modes[m]["full_test"]["brier_skill_score"]), 4) for m in MODE_ORDER]

    cyan = KC_TOKENS["cyan"]
    green = KC_TOKENS["green"]
    gold = KC_TOKENS["gold"]
    red = KC_TOKENS["red"]

    bss_min = 0.0 if min(bss_vals) >= 0 else round(math.floor(min(bss_vals) * 1.25 * 100) / 100, 2)
    bss_max = round(max(0.1, math.ceil(max(bss_vals) * 1.3 * 100) / 100), 2)

    option: Dict[str, Any] = {
        "grid": {"left": 48, "right": 48, "top": 34, "bottom": 28, "containLabel": False},
        "tooltip": {"trigger": "axis"},
        "xAxis": {"type": "category", "data": SHORT_LABELS, "axisLabel": {"interval": 0}},
        "yAxis": [
            {
                "type": "value",
                "name": "PASS / VETO Share",
                "nameGap": 8,
                "nameTextStyle": {"align": "left", "color": green},
                "min": 0,
                "max": 105,
                "interval": 25,
                "axisLabel": {"formatter": "{value}%"},
            },
            {
                "type": "value",
                "name": "Full-test BSS",
                "position": "right",
                "nameGap": 8,
                "nameTextStyle": {"align": "right", "color": cyan},
                "min": bss_min,
                "max": bss_max,
                "splitLine": {"show": False},
                "axisLine": {"show": True, "lineStyle": {"color": _hex_rgba(cyan, 0.4)}},
                "axisLabel": {"color": _hex_rgba(cyan, 0.9), "formatter": "{value}"},
            },
        ],
        "series": [
            {
                "name": "PASS Rate",
                "type": "bar",
                "stack": "decision",
                "yAxisIndex": 0,
                "data": pass_pct,
                "barMaxWidth": 22,
                "itemStyle": {"color": _hex_rgba(green, 0.55)},
                "emphasis": {"itemStyle": {"color": green}},
                "z": 2,
            },
            {
                "name": "VETO Rate",
                "type": "bar",
                "stack": "decision",
                "yAxisIndex": 0,
                "data": veto_pct,
                "barMaxWidth": 22,
                "itemStyle": {"color": _hex_rgba(red, 0.5)},
                "emphasis": {"itemStyle": {"color": red}},
                "z": 2,
            },
            {
                "name": "Full-test BSS",
                "type": "line",
                "yAxisIndex": 1,
                "data": bss_vals,
                "symbol": "diamond",
                "symbolSize": 7,
                "lineStyle": {"color": cyan, "width": 1.8},
                "itemStyle": {"color": cyan},
                "z": 5,
            },
        ],
    }

    is_live = bool(metrics.get("meta", {}).get("live_tabpfn_used", False))
    mdqo = modes[MDQO_KEY]
    point = modes[MODE_ORDER[1]]
    n_test = int(mdqo["n_test"])
    mdqo_pass = int(mdqo["n_pass"])
    point_pass = int(point["n_pass"])
    point_win = point.get("selective_win_rate")
    win_text = ("%.1f%%" % (100.0 * point_win)) if point_win is not None else "n/a"
    if mdqo_pass == 0:
        core = (
            "Strict Gate-7 (P>=0.58 & U<=0.25) vetoes all %d test bars; "
            "Point-Estimate passes %d at %s win-rate."
            % (n_test, point_pass, win_text)
        )
    else:
        win_text_mdqo = (
            "%.1f%%" % (100.0 * mdqo["selective_win_rate"])
            if mdqo.get("selective_win_rate") is not None
            else "n/a"
        )
        core = (
            "MDQO Gate-7 trades %d/%d test bars at %s selective win-rate; "
            "full-test BSS is %.3f."
            % (mdqo_pass, n_test, win_text_mdqo, float(mdqo["full_test"]["brier_skill_score"]))
        )
    prefix = "" if is_live else "Offline-demo surrogate: "
    copy = {
        "title": "Door 03b · Gate-7 Veto & Uncertainty (Live)" if is_live else "Door 03b · Gate-7 Veto & Uncertainty (Demo)",
        "subtitle": (
            "4 control modes · test n=%d · live TabPFN-4 v4_default · strict U<=0.25" % n_test
            if is_live
            else "4 control modes · test n=%d · offline surrogate · strict U<=0.25" % n_test
        ),
        "takeaway": prefix + core,
        "source": "shared/datasets/door15_rel_vol_regime.parquet",
        "metric": "PASS / VETO share · full-test BSS",
    }
    legend = [
        {"name": "PASS Rate", "color": green, "kind": "bar"},
        {"name": "VETO Rate", "color": red, "kind": "bar"},
        {"name": "Full-test BSS", "color": cyan, "kind": "line"},
    ]
    return option, copy, legend


def _load_chart2_series(
    metrics: Dict[str, Any], cache_path: Optional[Path]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str], List[str]]:
    path = _resolve_cache_path(None, metrics, cache_path)
    n_fallback = int(metrics.get("meta", {}).get("test_rows", 624)) or 624
    if path.exists():
        try:
            cache = np.load(path, allow_pickle=False)
            probas = np.asarray(cache["mdqo_p_win"], dtype=float)
            entropy = np.asarray(cache["mdqo_entropy"], dtype=float)
            caps = np.asarray(cache["mdqo_size_cap"], dtype=float)
            regime_caps = (
                np.asarray(cache["mdqo_gate7_regime_caps"], dtype=float)
                if "mdqo_gate7_regime_caps" in cache
                else np.zeros_like(probas)
            )
            states = [str(s) for s in cache["mdqo_regime_states"].astype(str).tolist()]
            timestamps = [str(t) for t in cache["test_timestamps"].astype(str).tolist()]
            if len(probas) and len(probas) == len(entropy) == len(caps) == len(states):
                if len(timestamps) != len(probas):
                    timestamps = [str(i) for i in range(len(probas))]
                if len(regime_caps) != len(probas):
                    regime_caps = np.zeros_like(probas)
                return probas, entropy, regime_caps, caps, states, timestamps
        except Exception:
            pass
    # Deterministic fallback for isolated chart tests only.
    probas = np.linspace(0.22, 0.72, n_fallback)
    entropy = np.asarray([-p * math.log2(p) - (1 - p) * math.log2(1 - p) for p in probas])
    regime_caps = np.ones(n_fallback)
    caps = np.zeros(n_fallback)
    states = ["P1_REGIME_LOCKED"] * n_fallback
    timestamps = ["2026-01-01"] * n_fallback
    return probas, entropy, regime_caps, caps, states, timestamps


def build_chart2_option(
    metrics: Dict[str, Any],
    *,
    cache_path: Optional[Path] = None,
    metrics_path: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, str], List[Dict[str, str]]]:
    """Build Chart 2: P_win, entropy U, size cap and P1..P6 regime zones."""
    if metrics_path is not None and cache_path is None:
        cache_path = _resolve_cache_path(Path(metrics_path), metrics, None)
    probas, entropy, regime_caps, caps, states, timestamps = _load_chart2_series(metrics, cache_path)
    n = len(probas)
    x_labels = [ts[:10] for ts in timestamps]

    cyan = KC_TOKENS["cyan"]
    green = KC_TOKENS["green"]
    gold = KC_TOKENS["gold"]
    red = KC_TOKENS["red"]
    amber = KC_TOKENS["amber"]
    violet = KC_TOKENS["violet"]
    regime_palette = {
        "red": red,
        "amber": amber,
        "green": green,
    }

    # Merge contiguous regime runs into markArea zones; label only the longest runs.
    runs: List[Dict[str, Any]] = []
    start = 0
    for i in range(1, n + 1):
        if i == n or states[i] != states[start]:
            runs.append({"start": start, "end": i - 1, "state": states[start], "length": i - start})
            start = i
    labeled_indices = {
        idx for idx, _ in sorted(enumerate(runs), key=lambda pair: -pair[1]["length"])[:3]
        if runs[idx]["length"] >= 30
    }
    mark_areas: List[Any] = []
    for idx, run in enumerate(runs):
        color_name = REGIME_COLORS.get(run["state"], "red")
        color = regime_palette[color_name]
        alpha = 0.045 if run["state"] == "P6_REGIME_GAMMA_CORRIDOR" else 0.065
        start_obj: Dict[str, Any] = {
            "xAxis": run["start"],
            "itemStyle": {"color": _hex_rgba(color, alpha)},
        }
        if idx in labeled_indices:
            start_obj["label"] = {
                "show": True,
                "formatter": REGIME_SHORT.get(run["state"], run["state"]),
                "color": _hex_rgba(color, 0.95),
                "fontSize": 8,
                "fontFamily": KC_TOKENS["mono"],
                "position": "insideTopLeft",
            }
        mark_areas.append([start_obj, {"xAxis": run["end"]}])

    p_win_data = [round(float(v), 4) for v in probas]
    entropy_data = [round(float(v), 4) for v in entropy]
    regime_cap_pct = [round(float(v) * 100.0, 2) for v in regime_caps]
    size_cap_pct = [round(float(v) * 100.0, 2) for v in caps]

    option: Dict[str, Any] = {
        "grid": {"left": 48, "right": 48, "top": 34, "bottom": 28, "containLabel": False},
        "tooltip": {"trigger": "axis"},
        "xAxis": {
            "type": "category",
            "data": x_labels,
            "axisLabel": {"interval": max(1, n // 6), "hideOverlap": True},
        },
        "yAxis": [
            {
                "type": "value",
                "name": "P_win / Entropy U",
                "nameGap": 8,
                "nameTextStyle": {"align": "left", "color": cyan},
                "min": 0.0,
                "max": 1.05,
                "splitNumber": 5,
                "axisLabel": {"formatter": "{value}"},
            },
            {
                "type": "value",
                "name": "Size Cap",
                "position": "right",
                "nameGap": 8,
                "nameTextStyle": {"align": "right", "color": gold},
                "min": 0,
                "max": 105,
                "interval": 25,
                "splitLine": {"show": False},
                "axisLine": {"show": True, "lineStyle": {"color": _hex_rgba(gold, 0.4)}},
                "axisLabel": {"color": _hex_rgba(gold, 0.9), "formatter": "{value}%"},
            },
        ],
        "series": [
            {
                "name": "P_win",
                "type": "line",
                "yAxisIndex": 0,
                "data": p_win_data,
                "symbol": "none",
                "lineStyle": {"color": cyan, "width": 1.8},
                "itemStyle": {"color": cyan},
                "z": 5,
                "markArea": {"silent": True, "data": mark_areas},
                "markLine": {
                    "silent": True,
                    "symbol": "none",
                    "animation": False,
                    "data": [
                        {
                            "yAxis": 0.58,
                            "lineStyle": {"color": gold, "type": "dashed", "width": 1.1},
                            "label": {
                                "show": True,
                                "formatter": "P-FLOOR 0.58",
                                "color": gold,
                                "fontSize": 8,
                                "fontFamily": KC_TOKENS["mono"],
                                "position": "insideEndTop",
                            },
                        },
                        {
                            "yAxis": 0.25,
                            "lineStyle": {"color": gold, "type": "dashed", "width": 1.1},
                            "label": {
                                "show": True,
                                "formatter": "U-CEIL 0.25",
                                "color": gold,
                                "fontSize": 8,
                                "fontFamily": KC_TOKENS["mono"],
                                "position": "insideStartTop",
                            },
                        },
                    ],
                },
            },
            {
                "name": "Entropy U",
                "type": "line",
                "yAxisIndex": 0,
                "data": entropy_data,
                "symbol": "none",
                "lineStyle": {"color": red, "width": 1.6, "type": "dashed"},
                "itemStyle": {"color": red},
                "z": 4,
            },
            {
                "name": "Regime Size Cap",
                "type": "line",
                "yAxisIndex": 1,
                "data": regime_cap_pct,
                "symbol": "none",
                "step": "end",
                "lineStyle": {"color": violet, "width": 1.5, "type": "dashed"},
                "itemStyle": {"color": violet},
                "z": 6,
            },
            {
                "name": "Effective Size Cap",
                "type": "line",
                "yAxisIndex": 1,
                "data": size_cap_pct,
                "symbol": "none",
                "step": "end",
                "lineStyle": {"color": gold, "width": 2.0},
                "itemStyle": {"color": gold},
                "z": 7,
            },
        ],
    }

    is_live = bool(metrics.get("meta", {}).get("live_tabpfn_used", False))
    mdqo = metrics["modes"][MDQO_KEY]
    n_test = int(mdqo["n_test"])
    regime_dist = mdqo.get("regime_distribution", {})
    dominant_state = max(regime_dist, key=lambda key: regime_dist.get(key, 0)) if regime_dist else "P1_REGIME_LOCKED"
    dominant_count = int(regime_dist.get(dominant_state, 0))
    dominant_phrase = REGIME_PHRASE.get(dominant_state, dominant_state)
    dominant_cap = REGIME_CAP_PCT.get(dominant_state, 0)
    trades = int(mdqo["n_trades"])
    if trades == 0:
        core = (
            "Gate-7 veto holds effective size_cap at 0%% across all %d test bars; "
            "%s covers %d bars (%.1f%%) at %d%% regime cap."
            % (
                n_test,
                dominant_phrase,
                dominant_count,
                100.0 * dominant_count / n_test if n_test else 0.0,
                dominant_cap,
            )
        )
    else:
        core = (
            "Gate-7 permits %d/%d test bars; %s covers %d bars at %d%% regime cap."
            % (trades, n_test, dominant_phrase, dominant_count, dominant_cap)
        )
    prefix = "" if is_live else "Offline-demo surrogate: "
    copy = {
        "title": "Door 03b · Regime State & Size Cap (Live)" if is_live else "Door 03b · Regime State & Size Cap (Demo)",
        "subtitle": (
            "%d bars · P_win, U, regime/effective cap · red P1/P4 · amber P2/3/5 · green P6" % n_test
            if is_live
            else "%d bars · P_win, U, cap · red P1/P4 · amber P2/3/5 · green P6 · demo" % n_test
        ),
        "takeaway": prefix + core,
        "source": "shared/datasets/door15_rel_vol_regime.parquet",
        "metric": "P_win · entropy U · effective size cap",
    }
    legend = [
        {"name": "P_win", "color": cyan, "kind": "line"},
        {"name": "Entropy U", "color": red, "kind": "dash"},
        {"name": "Regime Size Cap", "color": violet, "kind": "dash"},
        {"name": "Effective Size Cap", "color": gold, "kind": "line"},
        {"name": "P-Floor 0.58", "color": gold, "kind": "dash"},
        {"name": "U-Ceil 0.25", "color": gold, "kind": "dash"},
    ]
    return option, copy, legend


def render_chart1(
    metrics_path: Path,
    out_png: Path,
    out_html: Path,
    quiet: bool = False,
) -> Dict[str, Any]:
    metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    option, copy, legend = build_chart1_option(metrics)
    _validate_copy(copy)
    result = render_kc_chart(
        option,
        title=copy["title"],
        subtitle=copy["subtitle"],
        takeaway=copy["takeaway"],
        source=copy["source"],
        rows=int(metrics.get("meta", {}).get("test_rows", 624)),
        metric=copy["metric"],
        out_png=out_png,
        out_html=out_html,
        legend=legend,
    )
    if not quiet:
        print("[plot_mdqo_gate7] Chart 1 wrote %s (%s) and %s" % (result["png_path"], result["png_size"], result["html_path"]))
    return result


def render_chart2(
    metrics_path: Path,
    out_png: Path,
    out_html: Path,
    quiet: bool = False,
    cache_path: Optional[Path] = None,
) -> Dict[str, Any]:
    metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    option, copy, legend = build_chart2_option(metrics, cache_path=cache_path, metrics_path=Path(metrics_path))
    _validate_copy(copy)
    result = render_kc_chart(
        option,
        title=copy["title"],
        subtitle=copy["subtitle"],
        takeaway=copy["takeaway"],
        source=copy["source"],
        rows=int(metrics.get("meta", {}).get("test_rows", 624)),
        metric=copy["metric"],
        out_png=out_png,
        out_html=out_html,
        legend=legend,
    )
    if not quiet:
        print("[plot_mdqo_gate7] Chart 2 wrote %s (%s) and %s" % (result["png_path"], result["png_size"], result["html_path"]))
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Render Door 03b MDQO Gate-7 KC Terminal Cards.")
    parser.add_argument("--metrics", default=str(DEFAULT_METRICS), help="Path to results/metrics.json.")
    parser.add_argument("--cache", default=None, help="Path to flat telemetry NPZ (defaults to metrics meta cache_file).")
    parser.add_argument("--chart1-png", default=str(CHART1_PNG), help="Chart 1 output PNG path.")
    parser.add_argument("--chart1-html", default=str(CHART1_HTML), help="Chart 1 output HTML path.")
    parser.add_argument("--chart2-png", default=str(CHART2_PNG), help="Chart 2 output PNG path.")
    parser.add_argument("--chart2-html", default=str(CHART2_HTML), help="Chart 2 output HTML path.")
    parser.add_argument("--quiet", action="store_true", help="Suppress summary output.")
    args = parser.parse_args(argv)

    metrics_path = Path(args.metrics)
    render_chart1(metrics_path, Path(args.chart1_png), Path(args.chart1_html), quiet=args.quiet)
    render_chart2(
        metrics_path,
        Path(args.chart2_png),
        Path(args.chart2_html),
        quiet=args.quiet,
        cache_path=Path(args.cache) if args.cache else None,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
