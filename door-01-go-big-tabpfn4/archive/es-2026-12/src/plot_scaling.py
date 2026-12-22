#!/usr/bin/env python3
"""Door 01 — KC Orderflow Terminal ECharts for the context-scaling benchmark.

Reads ``results/metrics.json`` (written by ``src/benchmark_scaling.py``) and
renders two deterministic KC Terminal Cards via ``shared/kc_echarts_renderer.py``:

* ``results/scaling_auc_vs_rows.png`` + ``.html`` — dual-metric PR-AUC and
  Brier Skill Score vs context size (2k -> full), gold 10k subsample limit.
* ``results/tail_calibration_reliability.png`` + ``.html`` — reliability diagram
  in the high-volatility / gamma-stress slice: 10k subsample vs full context.

All PNGs are 2x Retina (1400x820 px); HTML files are standalone interactive
cards with the KC tooltip. Chart titles and takeaways state the execution mode
(live TabPFN-4 or offline-demo surrogate) from ``meta.offline_surrogate``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.kc_echarts_renderer import KC_TOKENS, render_kc_chart  # noqa: E402

DEFAULT_METRICS_PATH = DOOR_DIR / "results" / "metrics.json"
DEFAULT_OUT_DIR = DOOR_DIR / "results"
DATASET_REL = "shared/datasets/door01_go_big.parquet"


def _rgba(hex_color: str, alpha: float) -> str:
    raw = hex_color.lstrip("#")
    r, g, b = int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)
    return "rgba(%d,%d,%d,%.3g)" % (r, g, b, max(0.0, min(1.0, alpha)))


def load_metrics(path: Path = DEFAULT_METRICS_PATH) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            "Missing %s. Run `python3 src/benchmark_scaling.py --offline-demo` (or --live) first." % path
        )
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _primary_arm_id(payload: Dict[str, Any]) -> str:
    return str(payload["meta"]["tabpfn_arm_id"])


def _find_context(payload: Dict[str, Any], label: str) -> Dict[str, Any]:
    for row in payload["results"]:
        if row["context"]["label"] == label:
            return row
    raise KeyError("context %r not found in metrics.json" % label)


def _mode_tag(payload: Dict[str, Any]) -> str:
    return "offline-demo surrogate" if payload["meta"].get("offline_surrogate", True) else "live TabPFN-4 API"


def build_scaling_option(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Dual-axis PR-AUC & BSS scaling curve with gold 10k subsample markLine."""
    arm = _primary_arm_id(payload)
    rows = payload["results"]
    labels = [row["context"]["label"] for row in rows]
    pr_primary = [row["metrics"][arm]["pr_auc"] for row in rows]
    pr_hgb = [row["metrics"]["hist_gradient_boosting"]["pr_auc"] for row in rows]
    bss_primary = [row["metrics"][arm]["bss"] for row in rows]
    bss_hgb = [row["metrics"]["hist_gradient_boosting"]["bss"] for row in rows]
    classic_index = labels.index("10k") if "10k" in labels else 2
    classic_label = "CLASSIC 10K LIMIT"

    cyan = KC_TOKENS["cyan"]
    red = KC_TOKENS["red"]
    gold = KC_TOKENS["gold"]
    muted = KC_TOKENS["muted"]

    def line_series(name: str, data: List[Any], color: str, axis: int, dashed: bool = False) -> Dict[str, Any]:
        line_style: Dict[str, Any] = {"width": 2.0 if axis == 0 else 1.7, "color": color}
        if dashed:
            line_style["type"] = "dashed"
        return {
            "name": name,
            "type": "line",
            "yAxisIndex": axis,
            "data": data,
            "symbol": "circle",
            "symbolSize": 6,
            "smooth": 0.12,
            "lineStyle": line_style,
            "itemStyle": {"color": color},
            "emphasis": {"focus": "series"},
            "z": 5 if axis == 0 else 4,
        }

    option: Dict[str, Any] = {
        "grid": {"left": 46, "right": 48, "top": 36, "bottom": 28, "containLabel": False},
        "tooltip": {"trigger": "axis"},
        "xAxis": {
            "type": "category",
            "data": labels,
            "axisLabel": {"interval": 0},
        },
        "yAxis": [
            {
                "type": "value",
                "name": "PR-AUC",
                "splitNumber": 4,
                "scale": True,
            },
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
        "series": [
            line_series("TabPFN-4 PR-AUC", pr_primary, cyan, 0),
            line_series("HistGB PR-AUC", pr_hgb, red, 0),
            line_series("TabPFN-4 BSS", bss_primary, cyan, 1, dashed=True),
            line_series("HistGB BSS", bss_hgb, red, 1, dashed=True),
            {
                "name": "subsample limit marker",
                "type": "line",
                "yAxisIndex": 0,
                "data": [],
                "silent": True,
                "markLine": {
                    "silent": True,
                    "symbol": "none",
                    "data": [
                        {
                            "xAxis": labels[classic_index] if classic_index is not None else "10k",
                            "lineStyle": {"color": gold, "type": "dashed", "width": 1.2},
                            "label": {
                                "show": True,
                                "formatter": classic_label,
                                "color": gold,
                                "position": "end",
                                "rotate": 0,
                            },
                        }
                    ],
                },
            },
        ],
    }
    return option


def scaling_copy(payload: Dict[str, Any]) -> Dict[str, Any]:
    arm = _primary_arm_id(payload)
    ten_k = _find_context(payload, "10k")
    full = _find_context(payload, "full")
    p10 = ten_k["metrics"][arm]
    pfull = full["metrics"][arm]
    test_rows = int(full["metrics"][arm]["n"])
    eligible_rows = int(payload["embargo"]["train_rows_eligible"])
    offline = bool(payload["meta"].get("offline_surrogate", True))
    mode = _mode_tag(payload)
    subtitle = (
        "PR-AUC (L) & BSS (R) vs context · test %s rows · full %s train rows"
        % (format(test_rows, ","), format(eligible_rows, ","))
    )
    subject = "the TabPFN-4 %s" % mode if offline else "the %s" % mode
    takeaway = (
        "With full embargoed context %s reaches PR-AUC %.3f and BSS %+.3f, "
        "up from PR-AUC %.3f and BSS %+.3f at the classic 10k subsample."
        % (subject, pfull["pr_auc"], pfull["bss"], p10["pr_auc"], p10["bss"])
    )
    recency = payload.get("recency_weighting")
    if isinstance(recency, dict) and isinstance(recency.get("test_metrics"), dict):
        rtest = recency["test_metrics"]
        takeaway += (
            " Recency weighting (half-life %g sessions) reaches PR-AUC %.3f and BSS %+.3f."
            % (float(recency.get("selected_half_life_sessions", 0.0)), rtest.get("pr_auc", 0.0), rtest.get("bss", 0.0))
        )
    return {
        "title": "Door 01 · Context scaling (%s)" % ("offline demo" if offline else "live TabPFN-4"),
        "subtitle": subtitle,
        "takeaway": takeaway,
        "source": DATASET_REL,
        "rows": test_rows,
        "metric": "PR-AUC · BSS (test)",
    }


def build_reliability_option(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Reliability diagram of the high-vol stress slice: full vs 10k context."""
    arm = _primary_arm_id(payload)
    reliability = payload["reliability_high_vol"]
    full_key = "%s::full" % arm
    ten_key = "%s::10k" % arm
    if full_key not in reliability or ten_key not in reliability:
        raise KeyError("metrics.json is missing reliability bins for %s" % arm)
    full_bins = reliability[full_key]["bins"]
    ten_bins = reliability[ten_key]["bins"]
    full_points = [[b["mean_predicted"], b["observed_frequency"]] for b in full_bins]
    ten_points = [[b["mean_predicted"], b["observed_frequency"]] for b in ten_bins]

    cyan = KC_TOKENS["cyan"]
    red = KC_TOKENS["red"]
    gold = KC_TOKENS["gold"]

    option: Dict[str, Any] = {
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
        "yAxis": {
            "type": "value",
            "min": 0,
            "max": 1,
            "splitNumber": 5,
            "name": "OBSERVED FREQ.",
            "nameTextStyle": {"align": "left"},
            "nameGap": 8,
        },
        "series": [
            {
                "name": "TabPFN-4 · full context",
                "type": "line",
                "data": full_points,
                "symbol": "circle",
                "symbolSize": 8,
                "smooth": False,
                "lineStyle": {"color": cyan, "width": 2.0},
                "itemStyle": {"color": cyan},
                "z": 6,
            },
            {
                "name": "TabPFN-4 · 10k subsample",
                "type": "line",
                "data": ten_points,
                "symbol": "circle",
                "symbolSize": 8,
                "smooth": False,
                "lineStyle": {"color": red, "width": 1.8, "type": "dashed"},
                "itemStyle": {"color": red},
                "z": 5,
            },
            {
                "name": "Perfect calibration",
                "type": "line",
                "data": [[0.0, 0.0], [1.0, 1.0]],
                "symbol": "none",
                "silent": True,
                "lineStyle": {"color": gold, "width": 1.2, "type": "dashed"},
                "itemStyle": {"color": gold},
                "z": 2,
            },
        ],
    }
    return option


def reliability_copy(payload: Dict[str, Any]) -> Dict[str, Any]:
    arm = _primary_arm_id(payload)
    reliability = payload["reliability_high_vol"]
    full = reliability["%s::full" % arm]
    ten = reliability["%s::10k" % arm]
    n_rows = int(full["n"])
    test_rows = int(payload["regime_proxy"]["test_high_vol_rows"])
    subtitle = (
        "Reliability · high-vol stress slice · test %s rows · 10k vs full"
        % format(test_rows, ",")
    )
    offline = bool(payload["meta"].get("offline_surrogate", True))
    takeaway = (
        "In the high-volatility stress slice the %s 10k subsample has ECE %.3f and Brier %.3f "
        "versus ECE %.3f and Brier %.3f at full context."
        % (_mode_tag(payload), ten["ece"], ten["brier"], full["ece"], full["brier"])
    )
    return {
        "title": "Door 01 · Tail calibration (%s)" % ("offline demo" if offline else "live TabPFN-4"),
        "subtitle": subtitle,
        "takeaway": takeaway,
        "source": DATASET_REL,
        "rows": n_rows if n_rows else test_rows,
        "metric": "reliability · ECE · Brier",
    }


def plot_all(
    metrics_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    quiet: bool = False,
) -> Dict[str, Dict[str, Any]]:
    metrics_file = Path(metrics_path) if metrics_path is not None else DEFAULT_METRICS_PATH
    target = Path(out_dir) if out_dir is not None else DEFAULT_OUT_DIR
    target.mkdir(parents=True, exist_ok=True)
    payload = load_metrics(metrics_file)

    scaling_opt = build_scaling_option(payload)
    scaling_meta = scaling_copy(payload)
    scaling_result = render_kc_chart(
        scaling_opt,
        title=scaling_meta["title"],
        subtitle=scaling_meta["subtitle"],
        takeaway=scaling_meta["takeaway"],
        source=scaling_meta["source"],
        rows=scaling_meta["rows"],
        metric=scaling_meta["metric"],
        out_png=target / "scaling_auc_vs_rows.png",
        out_html=target / "scaling_auc_vs_rows.html",
    )

    rel_opt = build_reliability_option(payload)
    rel_meta = reliability_copy(payload)
    rel_result = render_kc_chart(
        rel_opt,
        title=rel_meta["title"],
        subtitle=rel_meta["subtitle"],
        takeaway=rel_meta["takeaway"],
        source=rel_meta["source"],
        rows=rel_meta["rows"],
        metric=rel_meta["metric"],
        out_png=target / "tail_calibration_reliability.png",
        out_html=target / "tail_calibration_reliability.html",
    )
    outputs = {"scaling": scaling_result, "reliability": rel_result}
    if not quiet:
        for name, res in outputs.items():
            print("[door01] chart %-11s PNG %s (%dx%d) HTML %s" % (
                name,
                Path(res["png_path"]).name,
                res["png_size"][0],
                res["png_size"][1],
                Path(res["html_path"]).name,
            ))
    return outputs


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Render Door 01 KC Terminal ECharts from results/metrics.json.")
    parser.add_argument("--metrics", default=None, help="Path to metrics.json (default: door-01-go-big-tabpfn4/results/metrics.json).")
    parser.add_argument("--out-dir", default=None, help="Output directory for PNG + HTML (default: door-01-go-big-tabpfn4/results).")
    parser.add_argument("--quiet", action="store_true", help="Suppress output.")
    args = parser.parse_args(argv)
    try:
        plot_all(
            metrics_path=Path(args.metrics) if args.metrics else None,
            out_dir=Path(args.out_dir) if args.out_dir else None,
            quiet=args.quiet,
        )
    except (FileNotFoundError, KeyError) as exc:
        print("[door01] ERROR: %s" % exc, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
