#!/usr/bin/env python3
"""KC Orderflow Terminal ECharts template for Door 17.

On opening day build a benchmark option from measured values and render it
through ``../shared/kc_echarts_renderer.py`` (``render_kc_chart``). The default
card size is 700x410 CSS pixels -> deterministic 1400x820 PNG at 2x scale, plus
standalone HTML. This template contains no task-specific results; never commit
placeholder data.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

DOOR_NUMBER = 17
DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.kc_echarts_renderer import KC_TOKENS, render_kc_chart  # noqa: E402

DEFAULT_WIDTH = 700
DEFAULT_HEIGHT = 410
DEFAULT_SCALE = 2
DEFAULT_OUT_DIR = DOOR_DIR / "results"
DATASET_SOURCE_PLACEHOLDER = "shared/datasets/<official_dataset>.parquet"


def _rgba(hex_color: str, alpha: float) -> str:
    raw = str(hex_color).lstrip("#")
    red, green, blue = (int(raw[i : i + 2], 16) for i in (0, 2, 4))
    return "rgba(%d,%d,%d,%.3g)" % (red, green, blue, max(0.0, min(1.0, float(alpha))))


def build_template_legend(
    *,
    baseline_label: str,
    tabpfn_label: str = "TabPFN-4",
    threshold: Optional[float] = None,
    threshold_label: Optional[str] = None,
) -> List[Dict[str, str]]:
    legend = [
        {"name": baseline_label, "color": KC_TOKENS["muted"], "kind": "bar"},
        {"name": tabpfn_label, "color": KC_TOKENS["cyan"], "kind": "bar"},
    ]
    if threshold is not None:
        legend.append(
            {
                "name": threshold_label or ("THRESHOLD %.2f" % float(threshold)),
                "color": KC_TOKENS["gold"],
                "kind": "dash",
            }
        )
    return legend


def build_template_option(
    *,
    baseline_label: str,
    baseline_value: float,
    tabpfn_label: str = "TabPFN-4",
    tabpfn_value: float,
    y_axis_name: str,
    threshold: Optional[float] = None,
    threshold_label: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a KC benchmark bar option from measured baseline/TabPFN-4 values."""
    values = [float(baseline_value), float(tabpfn_value)]
    if threshold is not None:
        values.append(float(threshold))
    series: List[Dict[str, Any]] = [
        {
            "name": baseline_label,
            "type": "bar",
            "data": [float(baseline_value)],
            "barMaxWidth": 36,
            "itemStyle": {"color": _rgba(KC_TOKENS["muted"], 0.72)},
            "emphasis": {"itemStyle": {"color": KC_TOKENS["muted"]}},
        },
        {
            "name": tabpfn_label,
            "type": "bar",
            "data": [float(tabpfn_value)],
            "barMaxWidth": 36,
            "itemStyle": {"color": _rgba(KC_TOKENS["cyan"], 0.62)},
            "emphasis": {"itemStyle": {"color": KC_TOKENS["cyan"]}},
        },
    ]
    if threshold is not None:
        label = threshold_label or ("THRESHOLD %.2f" % float(threshold))
        series.append(
            {
                "name": "threshold marker",
                "type": "bar",
                "data": [],
                "silent": True,
                "markLine": {
                    "silent": True,
                    "symbol": "none",
                    "animation": False,
                    "data": [
                        {
                            "yAxis": float(threshold),
                            "lineStyle": {
                                "color": KC_TOKENS["gold"],
                                "type": "dashed",
                                "width": 1.2,
                            },
                            "label": {
                                "show": True,
                                "formatter": label,
                                "position": "insideEndTop",
                                "color": KC_TOKENS["gold"],
                                "fontSize": 9,
                                "fontFamily": "ui-monospace, Menlo, monospace",
                            },
                        }
                    ],
                },
            }
        )
    y_axis: Dict[str, Any] = {
        "type": "value",
        "name": y_axis_name,
        "nameGap": 10,
        "nameTextStyle": {"align": "left"},
        "splitNumber": 4,
    }
    if min(values) >= 0:
        y_axis["min"] = 0
    return {
        "grid": {"left": 48, "right": 24, "top": 38, "bottom": 30, "containLabel": False},
        "tooltip": {"trigger": "axis"},
        "xAxis": {
            "type": "category",
            "data": ["Official test split"],
            "axisLabel": {"interval": 0},
        },
        "yAxis": y_axis,
        "series": series,
    }


def render_template_chart(
    *,
    out_dir: Optional[Path] = None,
    title: str,
    subtitle: str = "",
    takeaway: str,
    source: str = DATASET_SOURCE_PLACEHOLDER,
    rows: int,
    metric: str,
    baseline_label: str,
    baseline_value: float,
    tabpfn_label: str = "TabPFN-4",
    tabpfn_value: float,
    y_axis_name: str,
    threshold: Optional[float] = None,
    threshold_label: Optional[str] = None,
    stem: str = "benchmark",
    html_only: bool = False,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    png_scale: int = DEFAULT_SCALE,
) -> Dict[str, Any]:
    """Render a deterministic KC Terminal Card (1400x820 PNG + HTML) via shared renderer."""
    target_dir = Path(out_dir) if out_dir is not None else DEFAULT_OUT_DIR
    option = build_template_option(
        baseline_label=baseline_label,
        baseline_value=baseline_value,
        tabpfn_label=tabpfn_label,
        tabpfn_value=tabpfn_value,
        y_axis_name=y_axis_name,
        threshold=threshold,
        threshold_label=threshold_label,
    )
    legend = build_template_legend(
        baseline_label=baseline_label,
        tabpfn_label=tabpfn_label,
        threshold=threshold,
        threshold_label=threshold_label,
    )
    out_png = None if html_only else target_dir / (stem + ".png")
    out_html = target_dir / (stem + ".html")
    return render_kc_chart(
        option,
        title=title,
        subtitle=subtitle,
        takeaway=takeaway,
        source=source,
        rows=rows,
        metric=metric,
        out_png=out_png,
        out_html=out_html,
        legend=legend,
        width=width,
        height=height,
        png_scale=png_scale,
    )
