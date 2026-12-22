#!/usr/bin/env python3
"""Render the three repository-wide KC Terminal charts from live door metrics.

Reads only committed artifacts (``door-*/results/metrics.json``) and writes
deterministic 1400x820 PNG + interactive HTML pairs into ``shared/charts/``:

1. ``repo_live_scoreboard_bss`` - Brier Skill Score by door, primary clean arm
   vs best clean baseline (or climatology where no external baseline exists).
2. ``repo_ranking_snapshot`` - ROC-AUC and PR-AUC of the primary live arm per
   door (not a league table: targets and base rates differ).
3. ``repo_guardrails_vs_shortcuts`` - Door 15 clean vs leaky PR-AUC / ROC-AUC
   and Door 10 guarded vs unchecked evaluation pass rates.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SHARED_DIR = Path(__file__).resolve().parent
REPO_ROOT = SHARED_DIR.parent
for _path in (str(REPO_ROOT),):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from shared.kc_echarts_renderer import KC_TOKENS, render_kc_chart  # noqa: E402

DEFAULT_OUT_DIR = SHARED_DIR / "charts"
DOOR_KEYS = ("door_01", "door_03", "door_08", "door_10", "door_15")
DOOR_LABELS = (
    "01 · Go Big (INTERIM)",
    "03 · Grandmaster",
    "08 · Thinking",
    "10 · Agent",
    "15 · TabPFN-Rel",
)


def _load_json(rel_path: str) -> Dict[str, Any]:
    return json.loads((REPO_ROOT / rel_path).read_text(encoding="utf-8"))


def _rgba(color: str, alpha: float) -> str:
    raw = str(color).lstrip("#")
    red, green, blue = int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)
    return "rgba(%d,%d,%d,%.3g)" % (red, green, blue, alpha)


def _bss(metrics: Dict[str, Any]) -> float:
    value = metrics.get("bss", metrics.get("brier_skill_score", 0.0))
    return float(value)


def _bar_items(
    values: Sequence[float],
    color: str,
    alpha: float,
    formatter: Any,
) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for value in values:
        numeric = round(float(value), 6)
        items.append(
            {
                "value": numeric,
                "itemStyle": {"color": _rgba(color, alpha)},
                "label": {
                    "show": True,
                    "position": "bottom" if numeric < 0 else "top",
                    "formatter": formatter(numeric),
                },
            }
        )
    return items


def _style_labels(items: Sequence[Dict[str, Any]], offset: Optional[Sequence[int]] = None) -> None:
    for item in items:
        item["label"].update(
            {
                "show": True,
                "fontSize": 7,
                "fontFamily": KC_TOKENS["mono"],
                "color": KC_TOKENS["text"],
            }
        )
        if offset is not None:
            item["label"]["offset"] = list(offset)


def load_cross_door_data() -> Dict[str, Any]:
    """Extract primary clean arms, baselines and guardrail evidence for all five doors."""
    d01 = _load_json("door-01-go-big-tabpfn4/results/metrics.json")
    d03 = _load_json("door-03-impress-grandmaster/results/metrics.json")
    d08 = _load_json("door-08-tabpfn4-thinking/results/metrics.json")
    d10 = _load_json("door-10-best-predictive-agent/results/metrics.json")
    d15 = _load_json("door-15-tabpfn-rel/results/metrics.json")
    for name, payload in (("01", d01), ("03", d03), ("08", d08), ("10", d10), ("15", d15)):
        if not payload.get("meta", {}).get("live_tabpfn_used"):
            cache = payload.get("meta", {}).get("live_cache") or {}
            interim_ok = name == "01" and int(cache.get("keys_found", 0)) > 0
            if not interim_ok:
                raise RuntimeError("Door %s metrics are not marked live_tabpfn_used" % name)

    d01_cache = d01.get("meta", {}).get("live_cache") or {}
    d01_interim = not d01.get("meta", {}).get("live_tabpfn_used")
    if "results" in d01:
        full_d01 = next(r for r in d01["results"] if r["context"].get("is_full_context"))
        d01_primary = full_d01["metrics"]["tabpfn4_live"]
        d01_baseline = max(
            (full_d01["metrics"]["hist_gradient_boosting"], full_d01["metrics"]["logistic_regression"]),
            key=_bss,
        )
    else:
        # Binance Vision rebuild schema (schema_version 2.x): symbols -> rungs -> arms.
        btc = d01["symbols"]["BTCUSDT"]
        full_d01 = next(r for r in btc["rungs"] if r["context"]["label"] == "full")
        d01_primary = dict(full_d01["arms"]["tabpfn4_v4"]["metrics"])
        d01_primary["n"] = int(btc["split_counts"]["test"])
        candidates = [
            full_d01["arms"][arm]["metrics"]
            for arm in ("hist_gradient_boosting", "logistic_regression")
            if arm in full_d01["arms"]
        ]
        d01_baseline = max(candidates, key=_bss)

    d03_primary = d03["champion_test"]
    d03_baseline = max(
        (d03["rounds"][0]["test"], d03["reference_baselines"]["climatology"]["test"]),
        key=_bss,
    )

    d08_primary = d08["metrics"]["pooled"]["test"]["thinking_off"]

    d10_primary = d10["models"]["tabpfn4_live"]
    d10_baseline = max(
        (
            d10["models"]["logistic_regression"],
            d10["models"]["hist_gradient_boosting_uncalibrated"],
            d10["models"]["climatology_train_prevalence"],
        ),
        key=_bss,
    )

    d15_primary = d15["arms"]["manual_flattening_tabpfn4"]["metrics"]
    d15_baseline = max(
        (
            arm["metrics"]
            for key, arm in d15["arms"].items()
            if key not in ("manual_flattening_tabpfn4", "leaky_naive_join")
            and not arm.get("is_leaky_control")
        ),
        key=_bss,
    )

    return {
        "door_01": {
            "primary": d01_primary,
            "baseline": d01_baseline,
            "rows": int(d01_primary["n"]),
            "interim": bool(d01_interim),
            "cached": int(d01_cache.get("keys_found", 0)),
            "expected": int(d01_cache.get("keys_expected", 0)),
            "pending": len(d01_cache.get("pending_keys") or []),
            "charged_no_cache": sum(
                1
                for e in ((d01.get("live_ledger") or {}).get("entries") or [])
                if str(e.get("status") or "") not in ("ok", "failed") and int(e.get("actual_used") or 0) > 0
            ),
        },
        "door_03": {"primary": d03_primary, "baseline": d03_baseline, "rows": int(d03_primary["n"])},
        "door_08": {"primary": d08_primary, "baseline": {"bss": 0.0}, "rows": int(d08_primary["n_rows"])},
        "door_10": {"primary": d10_primary, "baseline": d10_baseline, "rows": int(d10_primary["n"])},
        "door_15": {
            "primary": d15_primary,
            "baseline": d15_baseline,
            "rows": int(d15["arms"]["manual_flattening_tabpfn4"]["rows_test"]),
        },
        "guardrails": {
            "d15_clean": d15_primary,
            "d15_leak": d15["arms"]["leaky_naive_join"]["metrics"],
            "d10_guarded": d10["evaluation_suite"]["kc_predictive_agent"],
            "d10_unchecked": d10["evaluation_suite"]["unchecked_baseline"],
            "queries_total": int(d10["router"]["total"]),
        },
    }


def _base_option(
    *,
    categories: Sequence[str],
    y_name: str,
    y_min: float,
    y_max: float,
    y_interval: float,
    series: Sequence[Dict[str, Any]],
    grid_top: int = 34,
) -> Dict[str, Any]:
    return {
        "grid": {"left": 44, "right": 18, "top": grid_top, "bottom": 34, "containLabel": False},
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow", "shadowStyle": {"color": "rgba(0,229,255,0.05)"}},
        },
        "xAxis": {
            "type": "category",
            "data": list(categories),
            "axisLabel": {"interval": 0, "fontSize": 8},
        },
        "yAxis": {
            "type": "value",
            "name": y_name,
            "nameGap": 8,
            "nameTextStyle": {"align": "left"},
            "min": y_min,
            "max": y_max,
            "interval": y_interval,
            "axisLabel": {"formatter": "{value}"},
        },
        "series": list(series),
    }


def _threshold_mark_line(value: float, label: str) -> Dict[str, Any]:
    return {
        "silent": True,
        "symbol": "none",
        "data": [
            {
                "yAxis": value,
                "lineStyle": {"color": KC_TOKENS["gold"], "type": "dashed", "width": 1.2},
                "label": {
                    "show": True,
                    "formatter": label,
                    "color": KC_TOKENS["gold"],
                    "fontSize": 8,
                    "fontFamily": KC_TOKENS["mono"],
                    "position": "insideMiddleTop",
                },
            }
        ],
    }


def _scoreboard_option(data: Dict[str, Any]) -> Dict[str, Any]:
    primary = [_bss(data[k]["primary"]) for k in DOOR_KEYS]
    baseline = [_bss(data[k]["baseline"]) for k in DOOR_KEYS]
    signed = lambda value: ("%+.3f" % value) if abs(value) >= 0.0005 else "+0.000"

    primary_items = _bar_items(primary, KC_TOKENS["cyan"], 0.72, signed)
    base_items = _bar_items(baseline, KC_TOKENS["muted"], 0.58, signed)
    for item in primary_items:
        value = float(item["value"])
        _style_labels([item], offset=(-9, 2 if value < 0 else -2))
    for item in base_items:
        value = float(item["value"])
        if abs(value) < 0.0005:
            item["label"]["position"] = "bottom"
            _style_labels([item], offset=(9, 8))
        else:
            _style_labels([item], offset=(9, 2 if value < 0 else -2))

    return _base_option(
        categories=DOOR_LABELS,
        y_name="BSS (test)",
        y_min=-0.25,
        y_max=0.15,
        y_interval=0.05,
        series=[
            {
                "name": "Primary arm (Door 01: interim cache)" if data["door_01"].get("interim") else "Live primary clean arm",
                "type": "bar",
                "data": primary_items,
                "barMaxWidth": 9,
                "barGap": "14%",
                "markLine": _threshold_mark_line(0, "CLIMATOLOGY 0.00"),
            },
            {
                "name": "Best clean baseline / climatology",
                "type": "bar",
                "data": base_items,
                "barMaxWidth": 9,
            },
        ],
    )


def _ranking_option(data: Dict[str, Any]) -> Dict[str, Any]:
    roc = [float(data[k]["primary"]["roc_auc"]) for k in DOOR_KEYS]
    pr = [float(data[k]["primary"]["pr_auc"]) for k in DOOR_KEYS]
    fmt = lambda value: "%.3f" % value
    roc_items = _bar_items(roc, KC_TOKENS["cyan"], 0.72, fmt)
    pr_items = _bar_items(pr, KC_TOKENS["blue"], 0.64, fmt)
    _style_labels(roc_items, offset=(-10, -2))
    _style_labels(pr_items, offset=(10, -2))
    return _base_option(
        categories=DOOR_LABELS,
        y_name="Score (test)",
        y_min=0,
        y_max=0.8,
        y_interval=0.2,
        series=[
            {
                "name": "ROC-AUC (primary arm; Door 01 interim)" if data["door_01"].get("interim") else "ROC-AUC (primary live arm)",
                "type": "bar",
                "data": roc_items,
                "barMaxWidth": 9,
                "barGap": "14%",
                "markLine": _threshold_mark_line(0.5, "ROC RANDOM 0.50"),
            },
            {
                "name": "PR-AUC (primary arm; Door 01 interim)" if data["door_01"].get("interim") else "PR-AUC (primary live arm)",
                "type": "bar",
                "data": pr_items,
                "barMaxWidth": 9,
            },
        ],
    )


def _guardrails_option(data: Dict[str, Any]) -> Dict[str, Any]:
    evidence = data["guardrails"]
    clean = evidence["d15_clean"]
    leak = evidence["d15_leak"]
    guarded = evidence["d10_guarded"]
    unchecked = evidence["d10_unchecked"]
    categories = (
        "Door 15 · PR-AUC",
        "Door 15 · ROC-AUC",
        "Door 10 · leak catch rate",
        "Door 10 · suite pass rate",
    )
    guarded_values = (
        clean["pr_auc"],
        clean["roc_auc"],
        guarded["leakage_catch_rate"],
        guarded["overall_pass_rate"],
    )
    shortcut_values = (
        leak["pr_auc"],
        leak["roc_auc"],
        unchecked["leakage_catch_rate"],
        unchecked["overall_pass_rate"],
    )
    fmt = lambda value: "%.3f" % value
    guarded_items = _bar_items(guarded_values, KC_TOKENS["cyan"], 0.72, fmt)
    shortcut_items = _bar_items(shortcut_values, KC_TOKENS["red"], 0.68, fmt)
    _style_labels(guarded_items)
    _style_labels(shortcut_items)
    for item in guarded_items + shortcut_items:
        item["label"]["distance"] = 4
    return _base_option(
        categories=categories,
        y_name="Score / rate (0–1)",
        y_min=0,
        y_max=1,
        y_interval=0.2,
        grid_top=30,
        series=[
            {
                "name": "Clean / guarded",
                "type": "bar",
                "data": guarded_items,
                "barMaxWidth": 9,
                "barGap": "14%",
            },
            {
                "name": "Leaky / unchecked",
                "type": "bar",
                "data": shortcut_items,
                "barMaxWidth": 9,
            },
        ],
    )


def render_all(out_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    target = Path(out_dir) if out_dir is not None else DEFAULT_OUT_DIR
    target.mkdir(parents=True, exist_ok=True)
    data = load_cross_door_data()
    evidence = data["guardrails"]
    total_rows = sum(int(data[key]["rows"]) for key in DOOR_KEYS)
    bss = {key: _bss(data[key]["primary"]) for key in DOOR_KEYS}
    roc = {key: float(data[key]["primary"]["roc_auc"]) for key in DOOR_KEYS}
    clean = evidence["d15_clean"]
    leak = evidence["d15_leak"]
    guarded = evidence["d10_guarded"]
    unchecked = evidence["d10_unchecked"]
    d01 = data["door_01"]
    d01_interim = bool(d01.get("interim"))
    pending_unit = "fit" if int(d01["pending"]) == 1 else "fits"
    d01_note = (
        "Door 01 INTERIM: %d/%d cached live rungs, %d PENDING, %d charged-no-cache"
        % (d01["cached"], d01["expected"], d01["pending"], d01.get("charged_no_cache", 0))
        if d01_interim
        else "Door 01 live complete"
    )
    primary_legend = "Primary arm (Door 01: interim cache)" if d01_interim else "Live primary clean arm"
    roc_legend = "ROC-AUC (primary arm; Door 01 interim)" if d01_interim else "ROC-AUC (primary live arm)"
    pr_legend = "PR-AUC (primary arm; Door 01 interim)" if d01_interim else "PR-AUC (primary live arm)"
    scoreboard_takeaway = (
        "Door 03 and Door 15 show positive skill (BSS %+.3f / %+.3f); Door 01 is interim (cached live full context "
        "%+.3f, %d %s PENDING, %d charged-no-cache), while Door 08 (%+.3f) and Door 10 (%+.3f) fall below their climatology baselines."
        % (bss["door_03"], bss["door_15"], bss["door_01"], d01["pending"], pending_unit, int(d01.get("charged_no_cache", 0)), bss["door_08"], bss["door_10"])
        if d01_interim
        else (
            "Door 03 and Door 15 show positive skill (BSS %+.3f / %+.3f) and Door 01 sits at parity "
            "(%+.3f), while Door 08 (%+.3f) and Door 10 (%+.3f) fall below their climatology baselines."
            % (bss["door_03"], bss["door_15"], bss["door_01"], bss["door_08"], bss["door_10"])
        )
    )
    ranking_takeaway = (
        "Doors 03 and 15 lead at ROC-AUC %.2f; Door 01 (interim cached live full context, %d %s PENDING) is near "
        "random at %.2f; Doors 08 and 10 sit at %.2f and %.2f. PR-AUC depends on each door's base rate, so this is "
        "a snapshot, not a league table."
        % (
            (roc["door_03"] + roc["door_15"]) / 2.0,
            d01["pending"],
            pending_unit,
            roc["door_01"],
            roc["door_08"],
            roc["door_10"],
        )
        if d01_interim
        else (
            "Doors 03 and 15 lead at ROC-AUC %.2f, Door 01 sits near random at %.2f, while Doors 08 and 10 "
            "sit at %.2f and %.2f; PR-AUC depends on each door's base rate, so this is a snapshot, not a league table."
            % ((roc["door_03"] + roc["door_15"]) / 2.0, roc["door_01"], roc["door_08"], roc["door_10"])
        )
    )

    charts: Tuple[Tuple[str, Dict[str, Any], Dict[str, Any]], ...] = (
        (
            "repo_live_scoreboard_bss",
            _scoreboard_option(data),
            {
                "title": "Brier Skill Score — 4 live doors + Door 01 interim" if d01_interim else "Five live doors · Brier Skill Score scoreboard",
                "subtitle": "Test splits: Door 01 repo-defined chronological; Doors 03/08/10/15 official/held-out · primary arm vs best clean baseline / climatology · " + d01_note,
                "takeaway": scoreboard_takeaway,
                "source": "door-01/03/08/10/15 results/metrics.json · " + d01_note,
                "rows": total_rows,
                "metric": "Brier Skill Score · test · primary arm vs baseline",
                "legend": [
                    {"name": primary_legend, "color": KC_TOKENS["cyan"], "kind": "bar"},
                    {"name": "Best clean baseline / climatology", "color": KC_TOKENS["muted"], "kind": "bar"},
                    {"name": "CLIMATOLOGY 0.00", "color": KC_TOKENS["gold"], "kind": "dash"},
                ],
            },
        ),
        (
            "repo_ranking_snapshot",
            _ranking_option(data),
            {
                "title": "Ranking power — 4 live doors + Door 01 interim" if d01_interim else "Ranking power across the five live doors",
                "subtitle": "Test splits: Door 01 repo-defined chronological; Doors 03/08/10/15 official/held-out · ROC-AUC & PR-AUC · different targets and base rates · " + d01_note,
                "takeaway": ranking_takeaway,
                "source": "door-01/03/08/10/15 results/metrics.json · " + d01_note,
                "rows": total_rows,
                "metric": "ROC-AUC · PR-AUC · test · primary arm",
                "legend": [
                    {"name": roc_legend, "color": KC_TOKENS["cyan"], "kind": "bar"},
                    {"name": pr_legend, "color": KC_TOKENS["blue"], "kind": "bar"},
                    {"name": "ROC RANDOM 0.50", "color": KC_TOKENS["gold"], "kind": "dash"},
                ],
            },
        ),
        (
            "repo_guardrails_vs_shortcuts",
            _guardrails_option(data),
            {
                "title": "Guardrails matter · clean vs leaky / unchecked",
                "subtitle": "Door 15 live test (n=624) · Door 10 25-query suite (n=25) · 0–1 scale",
                "takeaway": (
                    "Leakage inflates Door 15 PR-AUC by %+.3f and ROC-AUC by %+.3f, while Door 10's guardrails "
                    "catch %d/%d leakage prompts and pass %d/%d evaluations versus %d/%d and %d/%d unchecked."
                    % (
                        float(leak["pr_auc"]) - float(clean["pr_auc"]),
                        float(leak["roc_auc"]) - float(clean["roc_auc"]),
                        int(guarded["leakage_caught"]),
                        int(guarded["leakage_total"]),
                        int(guarded["passed"]),
                        int(evidence["queries_total"]),
                        int(unchecked["leakage_caught"]),
                        int(unchecked["leakage_total"]),
                        int(unchecked["passed"]),
                        int(evidence["queries_total"]),
                    )
                ),
                "source": "door-15 & door-10 results/metrics.json",
                "rows": "%d test rows + %d queries" % (data["door_15"]["rows"], evidence["queries_total"]),
                "metric": "PR-AUC · ROC-AUC · catch / pass rates",
                "legend": [
                    {"name": "Clean / guarded", "color": KC_TOKENS["cyan"], "kind": "bar"},
                    {"name": "Leaky / unchecked", "color": KC_TOKENS["red"], "kind": "bar"},
                ],
            },
        ),
    )

    rendered: List[Dict[str, Any]] = []
    for stem, option, meta in charts:
        rendered.append(
            render_kc_chart(
                option,
                title=meta["title"],
                subtitle=meta["subtitle"],
                takeaway=meta["takeaway"],
                source=meta["source"],
                rows=meta["rows"],
                metric=meta["metric"],
                out_png=target / (stem + ".png"),
                out_html=target / (stem + ".html"),
                legend=meta["legend"],
            )
        )
    return rendered


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Render repository-wide KC Terminal charts.")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Output directory.")
    args = parser.parse_args(argv)
    results = render_all(Path(args.out_dir))
    for result in results:
        size = result.get("png_size", (0, 0))
        print("[repo] %s (%dx%d)" % (result["png_path"], size[0], size[1]))
        print("[repo] %s" % result["html_path"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
