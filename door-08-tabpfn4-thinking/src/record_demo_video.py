#!/usr/bin/env python3
"""Record the Door 08 demo video from committed artifacts and ``VIDEO_SCRIPT.md``.

Rebuilds ``results/demo_video.mp4`` from the live TabPFN-4 artifacts without API
calls or credentials (the shared Kokoro model files download once if missing):

1. validates ``results/metrics.json`` (live thinking run + headline numbers) and
   ``results/timing.json`` (live wall-clock timings + Pareto proxy),
2. parses the eight narrated scene rows from ``VIDEO_SCRIPT.md``,
3. builds the 1920x1080 KC Terminal deck with both committed charts,
4. records the voice-over, timeline and H.264/AAC MP4 through
   :mod:`shared.demo_video` and :mod:`shared.tts_voice` (Kokoro ``af_heart``,
   speed 1.1, pronunciation normalization),
5. runs an optional ``hex transcribe`` transcript check when ``hex`` is on PATH.

Usage (from the repository root)::

    .venv/bin/python door-08-tabpfn4-thinking/src/record_demo_video.py
    .venv/bin/python door-08-tabpfn4-thinking/src/record_demo_video.py \\
        --work-dir /tmp/door08-video-work
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared import demo_video, tts_voice  # noqa: E402

DEFAULT_OUT = DOOR_DIR / "results" / "demo_video.mp4"
DEFAULT_METRICS = DOOR_DIR / "results" / "metrics.json"
DEFAULT_TIMING = DOOR_DIR / "results" / "timing.json"
DEFAULT_SCRIPT = DOOR_DIR / "VIDEO_SCRIPT.md"
DEFAULT_CHART_1 = DOOR_DIR / "results" / "pareto_thinking_tradeoff.png"
DEFAULT_CHART_2 = DOOR_DIR / "results" / "regime_thinking_delta.png"

DEFAULT_VOICE = tts_voice.DEFAULT_VOICE
DEFAULT_SPEED = tts_voice.DEFAULT_SPEED
MAX_DURATION_SECONDS = demo_video.MAX_DURATION_SECONDS
EXPECTED_SCENES = 8
# Terms the optional `hex transcribe` check should hear in the final video.
HEX_EXPECTED_TERMS = ("TabPFN", "0DTE", "short swing", "quota cap", "validation-derived gate")
LIVE_FOOTER = '● LIVE TABPFN-4 API · live_tabpfn_used: true · model_path="v4_default"'

SCENE_LABELS = (
    "title",
    "dataset",
    "method",
    "chart 1 · Pareto",
    "chart 2 · horizon delta",
    "gate",
    "timing + ablation",
    "failure modes + takeaway",
)

EXTRA_CSS = r"""
  .hero { margin-top: 58px; }
  .stack { margin-top: 18px; }
  .compact .info-card { min-height: 0; padding: 20px 24px; }
  .compact .info-card h3 { font-size: 24px; margin: 10px 0 6px; }
  .compact .info-card p { font-size: 17px; line-height: 1.38; }
  .compact .info-card .idx { font-size: 14px; }
  .two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 22px; align-items: start; }
  .panel { padding: 20px 24px; }
  .panel h3 { margin: 0 0 12px; font-size: 23px; color: #eef8fb; letter-spacing: -0.02em; }
  .panel .metric-table td, .panel .metric-table th { padding: 9px 12px; font-size: 18px; }
  .gate-banner { padding: 20px 26px; display: flex; align-items: center; justify-content: space-between; gap: 24px; border-left: 4px solid #ff5c8a; }
  .gate-banner .expr { font-family: "SF Mono", Menlo, Monaco, Consolas, monospace; font-size: 34px; font-weight: 700; color: #eef8fb; }
  .gate-banner .expr small { display: block; font-size: 15px; color: #7d98a6; letter-spacing: .12em; margin-bottom: 6px; font-weight: 600; }
  .gate-banner .side-note { text-align: right; font-family: "SF Mono", Menlo, Monaco, Consolas, monospace; font-size: 16px; color: #8fa7b4; line-height: 1.5; }
  .stat-note { margin-top: 14px; font-size: 18px; color: #8fa7b4; line-height: 1.45; }
  .stat-note strong { color: #eef8fb; }
"""


# ---------------------------------------------------------------------------
# Metrics + timing validation (fail closed)
# ---------------------------------------------------------------------------


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _close(actual: Any, expected: float, tol: float, label: str) -> None:
    if not isinstance(actual, (int, float)) or isinstance(actual, bool):
        raise RuntimeError("metrics.json field %s is missing or not numeric (got %r)." % (label, actual))
    if abs(float(actual) - expected) > tol:
        raise RuntimeError(
            "metrics.json no longer matches the recorded video script at %s: got %r, expected %.6g +/- %.1g. "
            "Update the narration, deck and VIDEO_SCRIPT.md before re-recording."
            % (label, actual, expected, tol)
        )


def verify_metrics(payload: Dict[str, Any]) -> None:
    """Fail closed if committed live metrics drift from the video script."""
    meta = payload.get("meta") or {}
    _require(meta.get("execution_mode") == "live", "Video script requires live metrics.json (execution_mode=live).")
    _require(meta.get("live_tabpfn_used") is True, "Video script requires live_tabpfn_used=true.")
    _require(meta.get("offline_surrogate") is not True, "Refusing to record from the offline-demo surrogate.")
    _require(meta.get("model_path") == "v4_default", "Expected model_path=v4_default in metrics.json.")
    _require(meta.get("thinking_effort_selected") == "micro", "Selected thinking effort changed.")

    dataset = payload.get("dataset") or {}
    _require(dataset.get("rows") == 4344, "Dataset row count changed.")
    _require(dataset.get("features") == 26, "Feature count changed.")
    _require(dataset.get("n_contexts") == 9, "Context count changed.")
    _require(len(dataset.get("all_nan_features") or []) == 12, "Always-NaN feature count changed.")
    splits = dataset.get("splits") or {}
    _require((splits.get("train") or {}).get("rows") == 3042, "Train split rows changed.")
    _require((splits.get("validation") or {}).get("rows") == 654, "Validation split rows changed.")
    _require((splits.get("test") or {}).get("rows") == 648, "Test split rows changed.")

    pooled = (payload.get("metrics") or {}).get("pooled") or {}
    test = pooled.get("test") or {}
    val = pooled.get("validation") or {}
    off, on, hybrid = test.get("thinking_off") or {}, test.get("thinking_on") or {}, test.get("hybrid") or {}
    for label, field, expected, tol in (
        ("test.off.brier", off.get("brier"), 0.322789, 5e-5),
        ("test.off.bss", off.get("bss"), -0.187458, 5e-5),
        ("test.off.roc_auc", off.get("roc_auc"), 0.421992, 5e-5),
        ("test.off.pr_auc", off.get("pr_auc"), 0.230524, 5e-5),
        ("test.on.brier", on.get("brier"), 0.379569, 5e-5),
        ("test.on.bss", on.get("bss"), -0.396335, 5e-5),
        ("test.hybrid.brier", hybrid.get("brier"), 0.322789, 5e-5),
        ("validation.off.brier", (val.get("thinking_off") or {}).get("brier"), 0.286078, 5e-5),
        ("validation.on.brier", (val.get("thinking_on") or {}).get("brier"), 0.298348, 5e-5),
    ):
        _close(field, expected, tol, label)

    gate = payload.get("gate") or {}
    _require((gate.get("policy") or {}).get("enabled_horizons") == [], "Gate must enable no horizons.")
    for split, rows in (("test", 648), ("validation", 654)):
        block = gate.get(split) or {}
        _require(block.get("routed_on_rows") == 0, "Gate routed rows on %s changed." % split)
        _close(block.get("routed_share"), 0.0, 1e-9, "gate.%s.routed_share" % split)
        _require(block.get("brier_hybrid") == block.get("brier_off"), "Hybrid must equal Thinking OFF.")
    deltas = (gate.get("delta_brier_by_horizon") or {}).get("test") or {}
    for label, field, expected in (
        ("gate.test.0dte", ((deltas.get("0dte") or {}).get("thinking_on")), 0.006443),
        ("gate.test.short_swing", ((deltas.get("short_swing") or {}).get("thinking_on")), 0.092099),
        ("gate.test.swing", ((deltas.get("swing") or {}).get("thinking_on")), -0.286335),
    ):
        _close(field, expected, 5e-5, label)
    tuning = ((gate.get("tuning") or {}).get("horizons")) or {}
    for label, field, expected in (
        ("tuning.0dte", ((tuning.get("0dte") or {}).get("validation_delta_brier_off_minus_on")), -0.015758),
        ("tuning.short_swing", ((tuning.get("short_swing") or {}).get("validation_delta_brier_off_minus_on")), -0.016522),
        ("tuning.swing", ((tuning.get("swing") or {}).get("validation_delta_brier_off_minus_on")), -0.003919),
    ):
        _close(field, expected, 5e-5, label)

    efforts = ((payload.get("thinking_effort_sweep") or {}).get("efforts")) or {}
    _close((((efforts.get("micro") or {}).get("validation")) or {}).get("brier"), 0.298348, 5e-5, "effort.micro.val_brier")
    _close((((efforts.get("mini") or {}).get("validation")) or {}).get("brier"), 0.298516, 5e-5, "effort.mini.val_brier")

    boot = ((payload.get("cluster_bootstrap") or {}).get("pooled")) or {}
    boot_off = (((boot.get("variants") or {}).get("thinking_off") or {}).get("brier")) or {}
    boot_on = (((boot.get("variants") or {}).get("thinking_on") or {}).get("brier")) or {}
    _close(boot_off.get("ci95_low"), 0.295257, 5e-5, "bootstrap.off.ci_low")
    _close(boot_off.get("ci95_high"), 0.349641, 5e-5, "bootstrap.off.ci_high")
    _close(boot_on.get("ci95_low"), 0.352107, 5e-5, "bootstrap.on.ci_low")
    _close(boot_on.get("ci95_high"), 0.408286, 5e-5, "bootstrap.on.ci_high")
    _close(
        ((((boot.get("delta_brier_off_minus_variant") or {}).get("thinking_on")) or {}).get("point")),
        -0.05678,
        5e-5,
        "bootstrap.delta.point",
    )

    ablation = payload.get("ablation_nan_handling") or {}
    arms = ablation.get("arms") or {}
    _close(((arms.get("native_nan_26") or {}).get("test") or {}).get("brier"), 0.322789, 5e-5, "ablation.native.brier")
    _close(((arms.get("active_13") or {}).get("test") or {}).get("brier"), 0.322789, 5e-5, "ablation.active13.brier")
    _close(
        ((arms.get("median_imputed_keep_empty_26") or {}).get("test") or {}).get("brier"),
        0.31872,
        5e-5,
        "ablation.imputed.brier",
    )
    _close(((ablation.get("test_brier_delta_vs_native") or {}).get("active_13_minus_native")), 0.0, 1e-9, "ablation.delta.active13")
    _close(
        ((ablation.get("test_brier_delta_vs_native") or {}).get("imputed_minus_native")),
        -0.004069,
        5e-5,
        "ablation.delta.imputed",
    )


def verify_timing(timing: Dict[str, Any]) -> None:
    """Fail closed if committed wall-clock timings drift from the video script."""
    _require(timing.get("mode") == "live", "Video script requires live timing.json (mode=live).")
    _require(timing.get("live_tabpfn_used") is True, "Video script requires live_tabpfn_used=true in timing.json.")
    variants = timing.get("variants") or {}
    off = variants.get("thinking_off") or {}
    on = variants.get("thinking_on_micro") or {}
    for label, field, expected, tol in (
        ("timing.off.fit_seconds", off.get("fit_seconds"), 1.580526, 1e-4),
        ("timing.on.fit_seconds", on.get("fit_seconds"), 68.455445, 1e-4),
        ("timing.off.total_seconds", off.get("total_seconds"), 2.495609, 1e-4),
        ("timing.on.total_seconds", on.get("total_seconds"), 77.448536, 1e-4),
    ):
        _close(field, expected, tol, label)
    pareto = timing.get("pareto_x") or {}
    _close((pareto.get("thinking_off") or {}).get("wall_ms_per_test_row"), 3.8512, 1e-3, "pareto.off.ms")
    _close((pareto.get("thinking_on") or {}).get("wall_ms_per_test_row"), 119.5193, 1e-3, "pareto.on.ms")


def _load_json(path: Path, label: str) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError("Missing %s — run the live benchmark first." % path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError("Invalid %s JSON at %s: %s" % (label, path, exc)) from exc
    if not isinstance(payload, dict):
        raise RuntimeError("%s must contain a JSON object." % label)
    return payload


def load_live_metrics(path: Path) -> Dict[str, Any]:
    payload = _load_json(path, "metrics.json")
    try:
        verify_metrics(payload)
    except (KeyError, TypeError, IndexError) as exc:
        raise RuntimeError(
            "metrics.json is missing or has malformed fields (%s: %s)." % (type(exc).__name__, exc)
        ) from exc
    return payload


def load_timing(path: Path) -> Dict[str, Any]:
    payload = _load_json(path, "timing.json")
    try:
        verify_timing(payload)
    except (KeyError, TypeError, IndexError) as exc:
        raise RuntimeError(
            "timing.json is missing or has malformed fields (%s: %s)." % (type(exc).__name__, exc)
        ) from exc
    return payload


def load_scenes(script_path: Path) -> List[str]:
    rows = demo_video.parse_script_scenes(script_path)
    if len(rows) != EXPECTED_SCENES:
        raise RuntimeError(
            "VIDEO_SCRIPT.md has %d narrated scenes, expected %d." % (len(rows), EXPECTED_SCENES)
        )
    return [row["narration"] for row in rows]


# ---------------------------------------------------------------------------
# Deck HTML
# ---------------------------------------------------------------------------


def _hero_body() -> str:
    return (
        '<div class="hero"><div>'
        '<div class="hero-kicker">%s %s</div>'
        '<h1>Door 08 —<br><span class="accent">TabPFN-4 Thinking</span></h1>'
        '<div class="subtitle">Is extra thinking compute worth its latency — and when should a fast path '
        "take the routine ticks? <strong>Live TabPFN-4 API results.</strong></div>"
        '<div class="hero-stats">'
        '<div class="stat"><div class="value">4,344</div><div class="label">Rows · 9 PIT contexts</div></div>'
        '<div class="stat"><div class="value">26</div><div class="label">Features · 12 always NaN</div></div>'
        '<div class="stat"><div class="value">648</div><div class="label">Official test rows</div></div>'
        '<div class="stat"><div class="value">0%%</div><div class="label">Ticks routed to Thinking ON</div></div>'
        "</div></div>"
        '<div class="card hero-side"><div class="head">Live result · official test split</div>'
        '<div class="row"><span>Thinking OFF · Brier</span><b class="cyan">0.3228</b></div>'
        '<div class="row"><span>Thinking ON · Brier</span><b class="red">0.3796</b></div>'
        '<div class="row"><span>OFF BSS / ON BSS</span><b>−0.187 / −0.396</b></div>'
        '<div class="row"><span>Validation-derived gate</span><b>enabled_horizons = []</b></div>'
        '<div class="row"><span>Pareto proxy · OFF / ON</span><b>3.85 / 119.52 ms</b></div>'
        '<div class="row"><span>Fit time · OFF / ON</span><b>1.58 / 68.46 s</b></div>'
        "</div></div>"
        % (
            demo_video.pill("● LIVE TABPFN-4 API"),
            demo_video.pill("MODEL_PATH v4_default · HOSTED", "gold"),
        )
    )


def _dataset_body() -> str:
    metrics = demo_video.metric_cards(
        [
            ("4,344", "Rows across 9 market contexts"),
            ("26", "Point-in-time features · 12 always NaN"),
            ("3,042", "Train rows · validation 654 · test 648"),
            ("648", "Official test rows · 28.4% positive"),
        ],
        count_class="",
    )
    cards = demo_video.info_cards(
        [
            (
                "01 · Missingness contract",
                "Native NaN preserved",
                "12 option-surface features are 100% NaN across the dataset; us10y is all-NaN in train. "
                "Effective missingness uses the 14 columns observed at least once.",
            ),
            (
                "02 · Horizons",
                "0DTE · short_swing · swing",
                "Three horizons across ES, SPX and SPY: 0DTE (225 test rows), short_swing (219) and "
                "swing (204) — 9 PIT contexts in one self-contained table.",
            ),
            (
                "03 · Chronological split",
                "70 / 15 / 15 per context",
                "Train 3,042 rows (positive rate 0.546), validation 654 (0.569), official test 648 "
                "(0.284). Test is evaluated once and never used for tuning.",
            ),
        ],
        accents=("cyan", "gold", "green"),
    )
    return '<div class="compact">%s<div class="stack">%s</div></div>' % (metrics, cards)


def _method_body() -> str:
    top = demo_video.info_cards(
        [
            (
                "01 · Thinking OFF",
                "Fast hosted TabPFN-4",
                "model_path <b>v4_default</b>, native NaN, 26 features, fit on 3,042 train rows. "
                "The routine fast path in the hybrid.",
            ),
            (
                "02 · Thinking ON",
                "Pooled multi-context thinking",
                "group_col=context · group_time_col=row_order · thinking_metric=log_loss; efforts "
                "<b>micro</b> and <b>mini</b>; no fit_with_cache, sample_weight or time_col.",
            ),
            (
                "03 · Validation-only gate",
                "Per-horizon Brier rule",
                "Enable Thinking ON for a horizon only if validation Brier(ON) &lt; Brier(OFF). "
                "Test split is never used to choose horizons or effort.",
            ),
        ],
        accents=("cyan", "green", "gold"),
    )
    bottom = demo_video.info_cards(
        [
            (
                "04 · Effort selection",
                "micro beats mini by 0.0002",
                "Validation Brier: micro 0.2983 vs mini 0.2985 (near-tie). Medium was skipped: "
                "estimate_cost quoted 2,966,400 quota units above the door cap.",
            ),
            (
                "05 · Uncertainty",
                "Cluster bootstrap · 1,000 reps",
                "Blocks over (horizon_key, row_order): 216 test clusters, three correlated symbols "
                "per block. Pooled and per-horizon Brier, BSS and log-loss CIs.",
            ),
            (
                "06 · Wall-clock separation",
                "Timings live in timing.json",
                "metrics.json stays wall-clock-free. The Pareto x-axis is fit + validation/test "
                "predict time per test tick from results/timing.json.",
            ),
        ],
        accents=("violet", "green", "gold"),
    )
    return '<div class="compact">%s<div class="stack">%s</div></div>' % (top, bottom)


def _chart1_body() -> str:
    side = (
        '<div class="side">'
        '<div class="side-card card">'
        '<div class="label">Official test · Thinking OFF</div>'
        '<div class="main-metric"><span class="mname">Brier</span><span class="mval">0.3228</span></div>'
        '<div class="main-metric"><span class="mname">BSS</span><span class="mval">−0.1875</span></div>'
        '<div class="row"><span>Wall-clock proxy</span><b>3.85 ms / tick</b></div>'
        '<div class="delta">ROC-AUC 0.4220 · PR-AUC 0.2305 · log loss 0.9052</div>'
        "</div>"
        '<div class="side-card red card">'
        '<div class="label">Official test · Thinking ON (micro)</div>'
        '<div class="main-metric"><span class="mname">Brier</span><span class="mval red">0.3796</span></div>'
        '<div class="main-metric"><span class="mname">BSS</span><span class="mval red">−0.3963</span></div>'
        '<div class="row"><span>Wall-clock proxy</span><b>119.52 ms / tick</b></div>'
        '<div class="delta">ROC-AUC 0.3712 · PR-AUC 0.2165 · log loss 1.0149</div>'
        "</div>"
        '<div class="side-card gold card">'
        '<div class="label">Gold line · 200 ms budget</div>'
        '<div class="row"><span>Hybrid gate</span><b>= Thinking OFF</b></div>'
        '<div class="delta">Validation-derived gate routes 0% of ticks to Thinking ON; the Hybrid '
        "marker overlays OFF at 3.85 ms / BSS −0.187.</div>"
        "</div></div>"
    )
    return (
        '<div class="chart-grid"><img class="chart-img" src="__CHART1__" '
        'alt="Door 08 live Thinking OFF vs ON Pareto frontier chart">%s</div>' % side
    )


def _chart2_body() -> str:
    side = (
        '<div class="side">'
        '<div class="side-card green card">'
        '<div class="label">Test Δ Brier · OFF − ON + = ON better</div>'
        '<div class="row"><span>0DTE</span><b class="green">+0.0064</b></div>'
        '<div class="row"><span>short_swing</span><b class="green">+0.0921</b></div>'
        '<div class="row"><span>swing</span><b class="red">−0.2863</b></div>'
        '<div class="delta">Test Brier: 0DTE 0.274 → 0.268 · short swing 0.405 → 0.313 · '
        "swing 0.288 → 0.574</div>"
        "</div>"
        '<div class="side-card gold card">'
        '<div class="label">Validation · ON − OFF + = ON worse</div>'
        '<div class="row"><span>0DTE</span><b>+0.0158</b></div>'
        '<div class="row"><span>short_swing</span><b>+0.0165</b></div>'
        '<div class="row"><span>swing</span><b>+0.0039</b></div>'
        '<div class="delta">ON is worse on all three horizons on validation — the gate refuses it '
        "everywhere.</div>"
        "</div>"
        '<div class="side-card card violet">'
        '<div class="label">Honest read</div>'
        '<div class="delta">Horizon slices are small (204–225 test rows). Test wins in two '
        "horizons reverse the validation picture; this is drift, not a tuning signal.</div>"
        "</div></div>"
    )
    return (
        '<div class="chart-grid"><img class="chart-img" src="__CHART2__" '
        'alt="Door 08 live Brier delta by horizon chart">%s</div>' % side
    )


def _gate_body() -> str:
    banner = (
        '<div class="gate-banner card">'
        '<div class="expr"><small>VALIDATION-DERIVED GATE POLICY</small>enabled_horizons = []</div>'
        '<div class="side-note">0 / 654 validation rows routed → 0.0%<br>'
        "0 / 648 test rows routed → 0.0%<br>hybrid = Thinking OFF on every metric</div>"
        "</div>"
    )
    cards = demo_video.info_cards(
        [
            (
                "01 · Effort sweep",
                "micro ≈ mini on validation",
                "Validation Brier: micro 0.2983 vs mini 0.2985. Micro selected on validation only "
                "(tie-break lower log loss, then micro before mini).",
            ),
            (
                "02 · Quota cap",
                "medium skipped",
                "estimate_cost quoted 2,966,400 quota units for a medium thinking fit — above the "
                "1,600,000 door cap. No claim is made about larger efforts.",
            ),
            (
                "03 · Gain-capture target",
                "0.90 target not met",
                "Pooled Thinking ON has no positive gain on validation or test; capture ratio is null. "
                "The gate correctly keeps all ticks on the fast OFF path.",
            ),
        ],
        accents=("gold", "red", "cyan"),
    )
    return '%s<div class="stack compact">%s</div>' % (banner, cards)


def _timing_ablation_body() -> str:
    timing_table = (
        '<div class="panel card"><h3>Live API wall-clock · timing.json</h3>'
        '<table class="metric-table"><thead><tr><th>Variant</th><th>Fit</th><th>Total</th><th>ms / tick</th></tr></thead><tbody>'
        '<tr class="hi"><td>Thinking OFF</td><td class="num">1.58 s</td><td class="num">2.50 s</td><td class="num">3.85</td></tr>'
        '<tr><td>Thinking ON (micro)</td><td class="num">68.46 s</td><td class="num">77.45 s</td><td class="num">119.52</td></tr>'
        '<tr><td>Thinking ON (mini)</td><td class="num">68.42 s</td><td class="num">77.30 s</td><td class="num">119.28</td></tr>'
        "</tbody></table>"
        '<div class="stat-note">Fit is <strong>43×</strong> slower for Thinking ON; total measured compute is '
        "<strong>31×</strong>.</div></div>"
    )
    ablation_table = (
        '<div class="panel card"><h3>NaN ablation · test Brier</h3>'
        '<table class="metric-table"><thead><tr><th>Arm</th><th>Features</th><th>Test Brier</th><th>Δ vs native</th></tr></thead><tbody>'
        '<tr class="hi"><td>Native NaN</td><td class="num">26</td><td class="num">0.3228</td><td class="num">—</td></tr>'
        '<tr><td>Active-13</td><td class="num">13</td><td class="num">0.3228</td><td class="num">+0.0000</td></tr>'
        '<tr><td>Median-imputed, keep-empty</td><td class="num">26</td><td class="num green">0.3187</td><td class="num">−0.0041</td></tr>'
        "</tbody></table>"
        '<div class="stat-note">Active-13 is identical to native-26; imputation helps Brier slightly but '
        "lowers validation ROC-AUC.</div></div>"
    )
    boot = (
        '<div class="note card"><strong>Cluster bootstrap · 1,000 replicates:</strong> test Brier 95% CI '
        "OFF [0.295, 0.350] vs ON [0.352, 0.408]; Δ Brier (OFF − ON) = <strong>−0.0568</strong>, "
        "95% CI [−0.0936, −0.0228] — the interval excludes zero and confirms OFF is better on pooled test."
        "</div>"
    )
    return '<div class="two-col">%s%s</div>%s' % (timing_table, ablation_table, boot)


def _failure_body() -> str:
    cards = demo_video.info_cards(
        [
            (
                "01 · Label drift",
                "Positive rate 0.546 → 0.284",
                "Train positive rate 0.546 vs test 0.284. Test-period label drift is large, so every "
                "test BSS against train climatology is negative.",
            ),
            (
                "02 · Test BSS",
                "All variants negative",
                "Thinking OFF −0.187 · Thinking ON −0.396 · Hybrid −0.187. Pooled test Brier is worse "
                "for Thinking ON (0.3796 vs 0.3228).",
            ),
            (
                "03 · Swing reversal",
                "Test swing Brier 0.288 vs 0.574",
                "On validation ON is worse on all three horizons; on test ON wins 0DTE and short_swing "
                "but degrades swing sharply. 204–225 test rows per horizon.",
            ),
        ],
        accents=("red", "gold", "violet"),
    )
    closing = demo_video.closing_block(
        "Live TabPFN-4 API · v4_default · official test 648 rows · honest negative result · "
        "code, timing, tests and charts in the public repo"
    )
    return '<div class="compact">%s</div>%s' % (cards, closing)


def build_deck_html(
    metrics_payload: Dict[str, Any],
    timing_payload: Dict[str, Any],
    chart1_png: Path = DEFAULT_CHART_1,
    chart2_png: Path = DEFAULT_CHART_2,
) -> str:
    verify_metrics(metrics_payload)
    verify_timing(timing_payload)
    chart1_uri = demo_video.data_uri_png(chart1_png)
    chart2_uri = demo_video.data_uri_png(chart2_png)
    total = EXPECTED_SCENES
    pill = demo_video.pill("● LIVE TABPFN-4 API")
    sections = [
        demo_video.scene_section(
            1,
            total,
            right="Door 08 / 08 · TabPFN-4 Thinking",
            heading="",
            subheading="",
            pill_html="",
            body_html=_hero_body(),
            footer_center="OFFICIAL TEST SPLIT · 648 ROWS · LIVE TABPFN-4 API",
            live_text=LIVE_FOOTER,
            show_title=False,
        ),
        demo_video.scene_section(
            2,
            total,
            right="Door 08 / 08 · Dataset",
            heading="Dataset · 9 PIT contexts, native NaN",
            subheading="door08_tabpfn4_thinking.parquet · 4,344 rows · 26 features · chronological 70/15/15 split",
            pill_html=pill,
            body_html=_dataset_body(),
            footer_center="DATASET · 9 CONTEXTS · 26 FEATURES · 12 ALWAYS-NaN",
            live_text=LIVE_FOOTER,
        ),
        demo_video.scene_section(
            3,
            total,
            right="Door 08 / 08 · Method",
            heading="Method · Thinking OFF vs ON on live TabPFN-4",
            subheading="Hosted v4_default · pooled multi-context thinking · validation-only gate and effort choice",
            pill_html=pill,
            body_html=_method_body(),
            footer_center="LIVE TABPFN-4 API · v4_default · TRAIN 3,042 / VAL 654 / TEST 648",
            live_text=LIVE_FOOTER,
        ),
        demo_video.scene_section(
            4,
            total,
            right="Door 08 / 08 · Chart 1 — Pareto",
            heading="Chart 1 · Thinking trade-off",
            subheading="Official test split · BSS vs mean wall-clock ms per test tick (log scale) · gold 200 ms budget",
            pill_html=pill,
            body_html=_chart1_body(),
            footer_center="OFFICIAL TEST SPLIT · 648 ROWS · THINKING OFF vs ON (MICRO)",
            live_text=LIVE_FOOTER,
        ),
        demo_video.scene_section(
            5,
            total,
            right="Door 08 / 08 · Chart 2 — horizon delta",
            heading="Chart 2 · Brier delta by horizon",
            subheading="Test Δ Brier = Brier(OFF) − Brier(model), split by 0DTE, short_swing and swing",
            pill_html=pill,
            body_html=_chart2_body(),
            footer_center="OFFICIAL TEST SPLIT · PER-HORIZON BRIER DELTA",
            live_text=LIVE_FOOTER,
        ),
        demo_video.scene_section(
            6,
            total,
            right="Door 08 / 08 · Adaptive gate",
            heading="Adaptive KC Hybrid gate · validation only",
            subheading="Thinking ON is enabled for a horizon only if validation Brier(ON) < Brier(OFF)",
            pill_html=pill,
            body_html=_gate_body(),
            footer_center="VALIDATION 654 ROWS · TEST 648 ROWS · 0% ROUTED",
            live_text=LIVE_FOOTER,
        ),
        demo_video.scene_section(
            7,
            total,
            right="Door 08 / 08 · Timing + ablation",
            heading="Cost story · timing and NaN ablation",
            subheading="Live API wall-clock from results/timing.json · live TabPFN-4 thinking OFF ablation on test",
            pill_html=pill,
            body_html=_timing_ablation_body(),
            footer_center="OFFICIAL TEST SPLIT · 648 ROWS · 216 BOOTSTRAP BLOCKS",
            live_text=LIVE_FOOTER,
        ),
        demo_video.scene_section(
            8,
            total,
            right="Door 08 / 08 · Failure modes",
            heading="Failure modes · honest negative result",
            subheading="Thinking ON did not generalize here, label drift is large, and the gate correctly refused it",
            pill_html=pill,
            body_html=_failure_body(),
            footer_center="DOOR 08 · TABPFN-4 THINKING · KRUPP CAPITAL",
            live_text=LIVE_FOOTER,
        ),
    ]
    html = demo_video.deck_html("Door 08 — TabPFN-4 Thinking", sections, css_extra=EXTRA_CSS)
    html = html.replace("__CHART1__", chart1_uri).replace("__CHART2__", chart2_uri)
    return html


# ---------------------------------------------------------------------------
# Recording + CLI
# ---------------------------------------------------------------------------


def record_video(
    *,
    out_path: Path,
    metrics_path: Path,
    timing_path: Path,
    script_path: Path,
    chart1_path: Path,
    chart2_path: Path,
    voice: str,
    speed: float,
    work_dir: Path,
    model_dir: Optional[Path] = None,
    hex_check: bool = True,
) -> Dict[str, Any]:
    metrics = load_live_metrics(metrics_path)
    timing = load_timing(timing_path)
    scenes = load_scenes(script_path)
    deck = build_deck_html(metrics, timing, chart1_path, chart2_path)
    return demo_video.record_demo(
        out_path=out_path,
        work_dir=work_dir,
        deck_html=deck,
        scenes=scenes,
        voice=voice,
        speed=speed,
        model_dir=model_dir,
        max_duration=MAX_DURATION_SECONDS,
        hex_check=hex_check,
        expected_terms=HEX_EXPECTED_TERMS,
    )


def _add_door_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--metrics", default=str(DEFAULT_METRICS), help="Live metrics.json path.")
    parser.add_argument("--timing", default=str(DEFAULT_TIMING), help="Live timing.json path.")
    parser.add_argument("--script", default=str(DEFAULT_SCRIPT), help="VIDEO_SCRIPT.md path.")
    parser.add_argument("--chart1", default=str(DEFAULT_CHART_1), help="Chart 1 PNG (pareto_thinking_tradeoff.png).")
    parser.add_argument("--chart2", default=str(DEFAULT_CHART_2), help="Chart 2 PNG (regime_thinking_delta.png).")


def main(argv: Optional[Sequence[str]] = None) -> int:
    return demo_video.run_video_cli(
        door_label="Door 08",
        description="Record the Door 08 demo video from committed live metrics, timing and charts.",
        default_out=DEFAULT_OUT,
        scene_labels=SCENE_LABELS,
        record_fn=record_video,
        door_arguments=_add_door_arguments,
        door_kwargs=lambda args: {
            "metrics_path": Path(args.metrics),
            "timing_path": Path(args.timing),
            "script_path": Path(args.script),
            "chart1_path": Path(args.chart1),
            "chart2_path": Path(args.chart2),
        },
        argv=argv,
    )


if __name__ == "__main__":
    sys.exit(main())
