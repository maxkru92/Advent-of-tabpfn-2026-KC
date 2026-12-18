#!/usr/bin/env python3
"""Record the Door 03b demo video from committed artifacts and VIDEO_SCRIPT.md.

Rebuilds ``results/demo_video.mp4`` from the live TabPFN-4 run without API
calls or credentials (the shared Kokoro model files download once if missing):

1. parses the six narrated scenes from ``VIDEO_SCRIPT.md``,
2. validates ``results/metrics.json`` (live run, headline numbers, cache
   telemetry) and the two committed KC Terminal charts,
3. builds the six-scene 1920x1080 deck (title, dataset + layers A-E, engine,
   chart 1, chart 2, limitations),
4. screenshots each scene with Playwright (Chrome/Chromium, headless),
5. synthesizes the voice-over through ``shared/tts_voice.py`` (Kokoro-82M,
   voice ``af_heart``, speed 1.1, natural pace, pronunciation normalization),
6. assembles the 48 kHz voice track, encodes H.264/AAC with ffmpeg through
   ``shared/demo_video.py`` and runs the optional ``hex transcribe`` check when
   ``hex`` is on PATH.

Usage (from the repository root)::

    .venv/bin/python door-03b-mdqo-gate7-monitor/src/record_demo_video.py
    .venv/bin/python door-03b-mdqo-gate7-monitor/src/record_demo_video.py \\
        --work-dir /tmp/door03b-video-work
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared import demo_video, tts_voice  # noqa: E402

DEFAULT_OUT = DOOR_DIR / "results" / "demo_video.mp4"
DEFAULT_SCRIPT = DOOR_DIR / "VIDEO_SCRIPT.md"
DEFAULT_METRICS = DOOR_DIR / "results" / "metrics.json"
DEFAULT_CHART_1 = DOOR_DIR / "results" / "gate7_veto_and_uncertainty.png"
DEFAULT_CHART_2 = DOOR_DIR / "results" / "regime_state_size_cap.png"
DEFAULT_CACHE = DOOR_DIR / "results" / "live_cache.npz"

DEFAULT_VOICE = tts_voice.DEFAULT_VOICE
DEFAULT_SPEED = tts_voice.DEFAULT_SPEED
MAX_DURATION_SECONDS = demo_video.MAX_DURATION_SECONDS
SCENE_COUNT = 6
SCENE_LABELS = (
    "title",
    "dataset & layers",
    "gate-7 engine",
    "chart 1 — veto & uncertainty",
    "chart 2 — regime caps",
    "limitations",
)
FOOTER_CENTER = "OFFICIAL TEST SPLIT · 624 BARS · LIVE TABPFN-4"
# Terms the optional `hex transcribe` check should hear in the final video.
HEX_EXPECTED_TERMS = ("Gate 7", "P win", "VETO", "TabPFN", "PR AUC", "ROC AUC", "MDQO")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _close(actual: Any, expected: float, tol: float, label: str) -> None:
    if not isinstance(actual, (int, float)) or isinstance(actual, bool) or not math.isfinite(actual):
        raise RuntimeError("metrics.json field %s is missing or not numeric (got %r)." % (label, actual))
    if abs(float(actual) - expected) > tol:
        raise RuntimeError(
            "metrics.json no longer matches the Door 03b video script at %s: got %r, expected %.6g +/- %.1g. "
            "Update the deck and VIDEO_SCRIPT.md before re-recording." % (label, actual, expected, tol)
        )


def verify_metrics(payload: Dict[str, Any], cache_path: Optional[Path] = None) -> None:
    """Fail closed if the committed live metrics drift from the video script."""
    meta = payload.get("meta") or {}
    _require(meta.get("door") == "door-03b-mdqo-gate7-monitor", "Unexpected door id in metrics.json.")
    _require(meta.get("execution_mode") == "live", "Video script requires live metrics.json (execution_mode=live).")
    _require(meta.get("live_tabpfn_used") is True, "Video script requires live_tabpfn_used=true.")
    _require(meta.get("engine_tabpfn") == "tabpfn4_live", "Expected tabpfn4_live engine in metrics.json.")
    _require(meta.get("tabpfn_model") == "v4_default", "Expected v4_default TabPFN model in metrics.json.")
    _require(
        meta.get("primary_dataset") == "shared/datasets/door15_rel_vol_regime.parquet",
        "Unexpected primary dataset path in metrics.json.",
    )
    _require(
        meta.get("supporting_dataset") == "shared/datasets/door08_tabpfn4_thinking.parquet",
        "Unexpected supporting dataset path in metrics.json.",
    )
    _require(meta.get("split_counts") == {"train": 2915, "validation": 625, "test": 624}, "Split counts changed.")
    _require(meta.get("test_rows") == 624, "Test row count changed.")
    data_gate = meta.get("data_gate") or {}
    _require(data_gate.get("status") == "passed", "Data gate status changed.")
    door15 = data_gate.get("door15") or {}
    _require(door15.get("rows") == 4164 and door15.get("features") == 21, "Door 15 dataset shape changed.")
    door08 = data_gate.get("door08") or {}
    _require(door08.get("rows") == 4344 and door08.get("features") == 26, "Door 08 dataset shape changed.")

    gate = meta.get("gate7_contract") or {}
    _close(gate.get("p_threshold"), 0.58, 1e-9, "gate7.p_threshold")
    _close(gate.get("u_threshold"), 0.25, 1e-9, "gate7.u_threshold")

    modes = payload.get("modes") or {}
    raw = modes.get("Unfiltered Raw Signals (No Gate 7)") or {}
    point = modes.get("Point-Estimate Filter Only (P >= 0.58, no U)") or {}
    gbdt = modes.get("GBDT Meta-Labeling Gate (HistGradientBoosting)") or {}
    mdqo = modes.get("MDQO Gate-7 TabPFN-4 Live (P >= 0.58 & U <= 0.25 + P1..P6)") or {}
    raw_full = raw.get("full_test") or {}
    for label, field, expected, tol in (
        ("raw.full_test.roc_auc", raw_full.get("roc_auc"), 0.677287, 5e-5),
        ("raw.full_test.pr_auc", raw_full.get("pr_auc"), 0.419548, 5e-5),
        ("raw.full_test.brier", raw_full.get("brier"), 0.16793, 5e-5),
        ("raw.full_test.bss", raw_full.get("brier_skill_score"), 0.077272, 5e-5),
        ("raw.full_test.ece", raw_full.get("ece"), 0.038938, 5e-5),
        ("gbdt.full_test.bss", (gbdt.get("full_test") or {}).get("brier_skill_score"), 0.012262, 5e-5),
        ("gbdt.full_test.roc_auc", (gbdt.get("full_test") or {}).get("roc_auc"), 0.640537, 5e-5),
        ("point.pass_rate", point.get("pass_rate"), 0.012821, 5e-6),
        ("point.selective_win_rate", point.get("selective_win_rate"), 0.875, 5e-4),
        ("point.selected.brier", (point.get("selected") or {}).get("brier"), 0.135131, 5e-5),
        ("point.selected.bss", (point.get("selected") or {}).get("brier_skill_score"), 0.727113, 5e-5),
    ):
        _close(field, expected, tol, label)
    _require(raw.get("n_test") == 624 and raw.get("n_trades") == 624, "Unfiltered mode counts changed.")
    _require(point.get("n_pass") == 8 and point.get("n_trades") == 8, "Point-Estimate pass count changed.")
    _require((point.get("selected") or {}).get("positives") == 7, "Point-Estimate positives changed.")
    _require(gbdt.get("n_pass") == 28, "GBDT gate pass count changed.")
    _require(mdqo.get("n_test") == 624 and mdqo.get("n_pass") == 0 and mdqo.get("n_trades") == 0, "Gate-7 outcome changed.")
    _require(mdqo.get("selected") is None, "Gate-7 selected metrics must stay null (zero trades).")
    _require((mdqo.get("gate7_distribution") or {}).get("VETO") == 624, "Gate-7 veto count changed.")
    mdqo_full = mdqo.get("full_test") or {}
    for label, field, expected, tol in (
        ("gate7.full_test.roc_auc", mdqo_full.get("roc_auc"), 0.677287, 5e-5),
        ("gate7.full_test.pr_auc", mdqo_full.get("pr_auc"), 0.419548, 5e-5),
        ("gate7.full_test.brier", mdqo_full.get("brier"), 0.16793, 5e-5),
        ("gate7.full_test.bss", mdqo_full.get("brier_skill_score"), 0.077272, 5e-5),
    ):
        _close(field, expected, tol, label)

    regimes = mdqo.get("regime_distribution") or {}
    _require(
        regimes
        == {
            "P1_REGIME_LOCKED": 0,
            "P2_REGIME_MACRO_ALARM": 584,
            "P3_REGIME_FLIP_TRANSITION": 0,
            "P4_REGIME_ACCEL_NEG": 30,
            "P5_REGIME_FLOW_PRESSURE": 0,
            "P6_REGIME_GAMMA_CORRIDOR": 10,
        },
        "Regime distribution changed.",
    )

    latest = payload.get("latest_signal") or {}
    _require(latest.get("timestamp_utc") == "2026-09-18 16:00:00+00:00", "Latest signal timestamp changed.")
    _close(latest.get("p_win"), 0.43277, 5e-5, "latest.p_win")
    _close(latest.get("entropy_u"), 0.986919, 5e-5, "latest.entropy_u")
    _require(latest.get("gate7_verdict") == "VETO", "Latest signal verdict changed.")
    _require(latest.get("regime_state") == "P2_REGIME_MACRO_ALARM", "Latest regime state changed.")
    _close(latest.get("regime_size_cap"), 0.5, 1e-9, "latest.regime_size_cap")
    _close(latest.get("effective_size_cap"), 0.0, 1e-9, "latest.effective_size_cap")

    if cache_path is not None and Path(cache_path).is_file():
        try:
            import numpy as np

            with np.load(cache_path, allow_pickle=False) as cache:
                probabilities = cache["mdqo_gate7_probas"]
                entropy = cache["mdqo_gate7_entropy"]
                verdicts = cache["mdqo_gate7_verdicts"]
        except Exception as exc:  # pragma: no cover - corrupt cache is reported clearly
            raise RuntimeError("Could not read live_cache.npz telemetry: %s" % exc) from exc
        _require(int(probabilities.shape[0]) == 624, "Telemetry cache test length changed.")
        _close(float(probabilities.max()), 0.8454, 5e-4, "cache.max_p_win")
        _require(int((probabilities >= 0.58).sum()) == 8, "Bars with P_win >= 0.58 changed.")
        _require(int(((entropy <= 0.25) & (probabilities < 0.5)).sum()) == 13, "Low-side U <= 0.25 bars changed.")
        _require(int(verdicts.size) == 624 and all(str(v) == "VETO" for v in verdicts), "Cache verdicts changed.")


def load_live_metrics(path: Path, cache_path: Optional[Path] = None) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError("Missing %s — run the live benchmark first." % path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError("Invalid metrics JSON at %s: %s" % (path, exc)) from exc
    if not isinstance(payload, dict):
        raise RuntimeError("metrics.json must contain a JSON object.")
    try:
        verify_metrics(payload, cache_path)
    except (KeyError, TypeError, IndexError) as exc:
        raise RuntimeError(
            "metrics.json is missing or has malformed fields (%s: %s)." % (type(exc).__name__, exc)
        ) from exc
    return payload


def load_script_scenes(script_path: Path) -> List[str]:
    """Return the six narrated scenes from VIDEO_SCRIPT.md, ready for TTS."""
    if not Path(script_path).is_file():
        raise FileNotFoundError("Missing video script: %s" % script_path)
    rows = demo_video.parse_script_scenes(Path(script_path))
    if len(rows) != SCENE_COUNT:
        raise RuntimeError(
            "Expected %d narrated scenes in %s, found %d." % (SCENE_COUNT, script_path, len(rows))
        )
    # Strip Markdown backticks from narration text before synthesis.
    return [row["narration"].replace("`", "").strip() for row in rows]


# ---------------------------------------------------------------------------
# Deck HTML
# ---------------------------------------------------------------------------

EXTRA_CSS = r"""
  .hero h1 { font-size: 74px; }
  .hero { margin-top: 58px; }
  .terminal { padding: 18px 22px; font-family: "SF Mono", Menlo, Monaco, Consolas, monospace; font-size: 18px; line-height: 1.55; }
  .terminal .tbar {
    display: flex; justify-content: space-between; align-items: center; gap: 16px;
    border-bottom: 1px solid #16242e; padding-bottom: 10px; margin-bottom: 14px;
    color: #7d98a6; font-size: 14px; letter-spacing: .12em; text-transform: uppercase;
  }
  .terminal .dot { color: #00ffbb; }
  .terminal .cmd { color: #eef8fb; }
  .terminal .l { margin: 4px 0; color: #9db4c0; white-space: pre-wrap; }
  .terminal .l b { color: #eef8fb; font-weight: 600; }
  .layers { display: grid; grid-template-columns: repeat(5, 1fr); gap: 14px; margin-top: 18px; }
  .layer { padding: 18px 18px 16px; border-left: 3px solid #00e5ff; min-height: 286px; }
  .layer.green { border-left-color: #00ffbb; }
  .layer.gold { border-left-color: #d4af37; }
  .layer.red { border-left-color: #ff5c8a; }
  .layer.violet { border-left-color: #a78bfa; }
  .layer .tag { font-family: "SF Mono", Menlo, Monaco, Consolas, monospace; font-size: 14px; letter-spacing: .14em; text-transform: uppercase; color: #00e5ff; font-weight: 700; }
  .layer.green .tag { color: #00ffbb; }
  .layer.gold .tag { color: #d4af37; }
  .layer.red .tag { color: #ff5c8a; }
  .layer.violet .tag { color: #a78bfa; }
  .layer h3 { margin: 12px 0 8px; font-size: 23px; line-height: 1.14; color: #eef8fb; letter-spacing: -0.02em; }
  .layer p { margin: 0; font-size: 16px; line-height: 1.42; color: #9db4c0; }
  .engine-grid { display: grid; grid-template-columns: 1.08fr 1fr; gap: 22px; align-items: start; }
  .stack { display: flex; flex-direction: column; gap: 14px; }
  .info-card.tight { min-height: 0; padding: 18px 22px; }
  .info-card.tight h3 { font-size: 24px; margin: 9px 0 6px; }
  .info-card.tight p { font-size: 17px; line-height: 1.4; }
  .split-note { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-top: 16px; }
"""


def _side_card(label: str, inner_html: str, variant: str = "") -> str:
    return '<div class="side-card card%s"><div class="label">%s</div>%s</div>' % (
        (" " + variant) if variant else "",
        label,
        inner_html,
    )


def _hero_scene(total: int) -> str:
    stats = (
        ("624", "Official test bars"),
        ("0 / 624", "Gate-7 passes · VETO"),
        ("584", "P2 macro-alarm bars (93.6%)"),
        ("0%", "Effective size cap on every bar"),
    )
    stat_html = "".join(
        '<div class="stat"><div class="value">%s</div><div class="label">%s</div></div>' % (value, label)
        for value, label in stats
    )
    side_rows = (
        ("PASS iff", "P_win ≥ 0.58 AND U ≤ 0.25"),
        ("Live max P_win", "0.8454"),
        ("Implied P_win for U ≤ 0.25", "≥ 0.9583"),
        ("Gate-7 outcome", "0 PASS · 624 VETO"),
        ("Trades", "0 · NO TRADE"),
    )
    side_html = "".join(
        '<div class="row"><span>%s</span><b>%s</b></div>' % (label, value) for label, value in side_rows
    )
    body = (
        '<div class="hero">'
        "<div>"
        '<div class="hero-kicker">'
        + demo_video.pill("● LIVE TABPFN-4")
        + demo_video.pill("TRACK B · IN THE WILD", "gold")
        + demo_video.pill("FAIL-CLOSED", "red")
        + "</div>"
        "<h1>Door 03b —<br><span class=\"accent\">MDQO Gate-7</span><br>Derivatives Desk Monitor</h1>"
        '<div class="subtitle">A clean risk-control engine: <strong>fail-closed data gate</strong>, '
        "Gate-7 veto with <strong>epistemic entropy U</strong>, and a <strong>P1→P6 regime state-machine</strong> "
        "with dynamic position sizing.</div>"
        '<div class="hero-stats">' + stat_html + "</div>"
        "</div>"
        '<div class="card hero-side"><div class="head">Gate-7 contract · fail closed</div>'
        + side_html
        + '<div class="delta" style="margin-top:12px;font-size:15px;color:#7d98a6;line-height:1.4">'
        "Invalid or non-finite probabilities fail closed as NO_TRADE with size cap 0.</div>"
        "</div>"
        "</div>"
    )
    return demo_video.scene_section(
        1,
        total,
        right='Door 03b / 08 · MDQO Gate-7 Derivatives Desk Monitor',
        heading="Door 03b — MDQO Gate-7 Derivatives Desk Monitor",
        subheading="Track B \"In the Wild\" · risk-control engine with live TabPFN-4",
        body_html=body,
        footer_center='DOOR 03b · TRACK B "IN THE WILD" · KRUPP CAPITAL',
        show_title=False,
    )


def _dataset_scene(total: int) -> str:
    metrics = demo_video.metric_cards(
        [
            ("4,164", "Hourly ES observations · Door 15 primary"),
            ("21", "Point-in-time features · official 2,915 / 625 / 624 split"),
            ("4,344", "Door 08 supporting rows · 26 features · native-NaN contract"),
            ("5", "Deterministic layers A → E · fail-closed before any model call"),
        ]
    )
    layers = [
        ("Layer A", "TabPFN-4 adapter", "Live hosted <b>v4_default</b> TabPFN-4 on native-NaN PIT features: one fit on train, one combined validation + test predict call. Cached by content hash."),
        ("Layer B", "Gate-7 veto", "Normalized binary entropy <b>U</b>; PASS only if <b>P_win ≥ 0.58 AND U ≤ 0.25</b>, else VETO with size cap 0. Invalid input → NO_TRADE."),
        ("Layer C", "P1..P6 regimes", "Priority <b>P1 &gt; P2 &gt; P3 &gt; P4 &gt; P5 &gt; P6</b> with Schmitt hysteresis and caps of <b>0 / 50 / 100%</b>: lock, macro alarm, flip, accel-neg, flow, corridor."),
        ("Layer D", "Desk monitor", "Four control modes on the official 624-bar test split: unfiltered, Point-Estimate, GBDT meta gate, MDQO Gate-7. Sequential state-machine pass, no rolling refits."),
        ("Layer E", "Strict telemetry", "Strict JSON metrics, separate wall-clock timing file and a flat non-pickled NPZ cache with probabilities, entropy, verdicts, regimes and caps."),
    ]
    accents = ("", "green", "red", "gold", "violet")
    layer_html = "".join(
        '<div class="layer card %s"><div class="tag">%s</div><h3>%s</h3><p>%s</p></div>'
        % (accent, tag, title, body)
        for (tag, title, body), accent in zip(layers, accents)
    )
    body = metrics + '<div class="layers">' + layer_html + "</div>"
    return demo_video.scene_section(
        2,
        total,
        right="Door 03b / 08 · Dataset & layers A–E",
        heading="Dataset &amp; five deterministic layers",
        subheading="door15_rel_vol_regime.parquet primary · door08_tabpfn4_thinking.parquet fail-closed PIT contract · Layer A–E",
        body_html=body,
        pill_html=demo_video.pill("● LIVE TABPFN-4"),
        footer_center=FOOTER_CENTER,
    )


def _engine_scene(total: int) -> str:
    terminal = (
        '<div class="terminal card">'
        '<div class="tbar"><span>run_desk_monitor.py</span><span class="dot">● live hosted TabPFN-4</span></div>'
        '<div class="l cmd">$ python3 door-03b-mdqo-gate7-monitor/src/run_desk_monitor.py --live</div>'
        '<div class="l">[data gate] <b>PASSED</b> · schema · NaN drift · split counts · PIT timestamps</div>'
        '<div class="l">[Door 08] <b>native-NaN contract PASSED</b> · 12 always-NaN features preserved</div>'
        '<div class="l">[Layer A] live v4_default · <b>one fit + one combined predict</b></div>'
        '<div class="l">[Layer B] Gate-7: PASS iff <b>P_win ≥ 0.58 AND U ≤ 0.25</b></div>'
        '<div class="l">[Layer C] P1..P6 priority · hysteresis · caps 0 / 50 / 100%</div>'
        '<div class="l">[Layer D] 4 modes on official test split · <b>624 bars</b></div>'
        '<div class="l">[Layer E] metrics · telemetry cache · <b>OK — 0 findings</b></div>'
        '<div class="l" style="margin-top:10px;color:#00ffbb">DATA GATE: PASSED · MDQO Gate-7: 0 PASS · 624 VETO · NO TRADE</div>'
        "</div>"
    )
    cards = (
        '<div class="stack">'
        '<div class="info-card card tight green"><div class="idx">01 · Fail-closed data gate</div>'
        "<h3>Checked before every model call</h3>"
        "<p>Schema, NaN-drift, split-count and PIT timestamp checks run first on Door 15; Door 08 adds the native-NaN contract. Any drift fails the run before a model call.</p></div>"
        '<div class="info-card card tight"><div class="idx">02 · Gate-7 veto &amp; entropy</div>'
        "<h3>U = normalized binary entropy</h3>"
        "<p>PASS only if <b>P_win ≥ 0.58 AND U ≤ 0.25</b>. Because U(0.58) = 0.980, the entropy ceiling implies <b>P_win ≥ 0.9583</b> on the positive side; everything else is VETO with cap 0.</p></div>"
        '<div class="info-card card tight gold"><div class="idx">03 · Regime state-machine</div>'
        "<h3>P1 over P2 over P3 over P4 over P5 over P6</h3>"
        "<p>Schmitt hysteresis on P2 and P3; size caps <b>0 / 50 / 100%</b>. Effective cap = min(regime cap, Gate-7 cap); Gate-7 veto forces 0%.</p></div>"
        "</div>"
    )
    body = '<div class="engine-grid">' + terminal + cards + "</div>"
    return demo_video.scene_section(
        3,
        total,
        right="Door 03b / 08 · Engine",
        heading="Fail-closed engine · one fit, one predict",
        subheading="python3 src/run_desk_monitor.py --live · Gate-7 veto, P1..P6 regime machine, four control modes",
        body_html=body,
        pill_html=demo_video.pill("● LIVE TABPFN-4"),
        footer_center=FOOTER_CENTER,
    )


def _chart_scenes(total: int, chart1_png: Path, chart2_png: Path) -> List[str]:
    chart1_uri = demo_video.data_uri_png(chart1_png)
    chart2_uri = demo_video.data_uri_png(chart2_png)

    side1 = (
        _side_card(
            "Live TabPFN-4 · full test · 624 bars",
            '<div class="main-metric"><span class="mname">ROC-AUC</span><span class="mval">0.6773</span></div>'
            '<div class="main-metric"><span class="mname">PR-AUC</span><span class="mval">0.4195</span></div>'
            '<div class="main-metric"><span class="mname">Brier</span><span class="mval">0.1680</span></div>'
            '<div class="main-metric"><span class="mname">BSS</span><span class="mval green">+0.0773</span></div>'
            '<div class="delta">ECE 0.0389 · GBDT direct-classifier baseline BSS +0.0123</div>',
        )
        + _side_card(
            "Gate-7 outcome · official test split",
            '<div class="row"><span>MDQO Gate-7 PASS</span><b class="red">0 / 624 · 0.0%</b></div>'
            '<div class="row"><span>VETO</span><b>624</b></div>'
            '<div class="row"><span>Trades · effective cap</span><b>0 · 0%</b></div>'
            '<div class="delta">Point-Estimate only (P ≥ 0.58, no U): 8 / 624 pass · 7 of 8 positive · 1.28% sample, not decisive.</div>',
            "gold",
        )
        + _side_card(
            "Why zero passes · entropy ceiling",
            '<div class="row"><span>Live max P_win</span><b>0.8454</b></div>'
            '<div class="row"><span>Bars with P_win ≥ 0.58</span><b>8</b></div>'
            '<div class="row"><span>Bars with U ≤ 0.25</span><b>13</b></div>'
            '<div class="delta">U ≤ 0.25 with P ≥ 0.58 requires P ≥ 0.9583; the two sets never intersect → 624 VETO.</div>',
            "red",
        )
    )
    scene4 = demo_video.scene_section(
        4,
        total,
        right="Door 03b / 08 · Chart 1 — Gate-7 veto & uncertainty",
        heading="Chart 1 · Gate-7 veto &amp; uncertainty",
        subheading="Green PASS / red VETO stacked bars · cyan full-test BSS line · live TabPFN-4 on 624 official test bars",
        body_html='<div class="chart-grid"><img class="chart-img" src="%s" alt="Door 03b Gate-7 veto and uncertainty chart">'
        '<div class="side">%s</div></div>' % (chart1_uri, side1),
        pill_html=demo_video.pill("● LIVE TABPFN-4"),
        footer_center="OFFICIAL TEST SPLIT · 624 BARS · GATE-7 VETO",
    )

    side2 = (
        _side_card(
            "Regime telemetry · MDQO Gate-7 · 624 bars",
            '<div class="row"><span>P2 macro alarm</span><b>584 · 93.6% · cap 50%</b></div>'
            '<div class="row"><span>P4 accel-neg</span><b>30 · 4.8% · cap 0%</b></div>'
            '<div class="row"><span>P6 corridor</span><b>10 · 1.6% · cap 100%</b></div>'
            '<div class="delta">P1 hard lock, P3 flip and P5 flow pressure: 0 bars on this test split.</div>',
        )
        + _side_card(
            "Effective size cap · every bar",
            '<div class="main-metric"><span class="mname">Effective cap</span><span class="mval red">0%</span></div>'
            '<div class="delta">Gate-7 veto overrides the regime cap on all 624 bars: min(regime cap, 0) = 0 → NO TRADE.</div>',
            "red",
        )
        + _side_card(
            "Latest test bar · 2026-09-18 16:00 UTC",
            '<div class="row"><span>P_win · entropy U</span><b>0.4328 · 0.9869</b></div>'
            '<div class="row"><span>Gate-7 verdict</span><b class="red">VETO</b></div>'
            '<div class="row"><span>Regime · cap</span><b>P2 macro alarm · 50%</b></div>'
            '<div class="delta">Effective cap 0.0% → NO TRADE.</div>',
            "gold",
        )
    )
    scene5 = demo_video.scene_section(
        5,
        total,
        right="Door 03b / 08 · Chart 2 — regime telemetry & caps",
        heading="Chart 2 · Regime telemetry &amp; size caps",
        subheading="Cyan P_win · red dashed entropy U · violet regime cap · gold effective cap · shaded P1..P6 zones",
        body_html='<div class="chart-grid"><img class="chart-img" src="%s" alt="Door 03b regime state and size cap chart">'
        '<div class="side">%s</div></div>' % (chart2_uri, side2),
        pill_html=demo_video.pill("● LIVE TABPFN-4"),
        footer_center="OFFICIAL TEST SPLIT · 624 BARS · P1..P6 REGIMES",
    )
    return [scene4, scene5]


def _limits_scene(total: int) -> str:
    cards = demo_video.info_cards(
        [
            (
                "01 · Entropy ceiling",
                "Zero trades is intended",
                "Fail-closed under the strict U ≤ 0.25 ceiling (P_win ≥ 0.9583 with P ≥ 0.58). It is not a claim that the threshold should be relaxed on test data; recalibrate only on separate validation data.",
            ),
            (
                "02 · Proxy regimes",
                "P4 and P5 are simple proxies",
                "P4 uses rv_4h &lt; rv_24h; P5 uses |volume_z_120| ≥ 2.5. P3 and P5 never trigger on this test split; P1 hard lock is only exercised in unit tests.",
            ),
            (
                "03 · No execution",
                "Research benchmark only",
                "No broker client, order router or position ledger. Max DD is a unitless 1%-scaled proxy; no transaction costs, slippage or funding are modelled. Not a trading claim.",
            ),
            (
                "04 · Live &amp; offline honesty",
                "Live TabPFN-4 verified",
                "Charts and numbers are live hosted v4_default results on the official split. The offline-demo surrogate is stored separately and never overwrites live artifacts.",
            ),
        ],
        columns="two",
        accents=("cyan", "gold", "red", "green"),
    )
    closing = demo_video.closing_block(
        "Door 03b · MDQO Gate-7 Derivatives Desk Monitor · live TabPFN-4 · 624 test bars · 0 trades · 51 tests"
    )
    body = cards + closing
    return demo_video.scene_section(
        6,
        total,
        right="Door 03b / 08 · Limitations & takeaway",
        heading="Honest limits &amp; takeaway",
        subheading="Fail-closed risk control · zero trades on the official test split · no threshold tuning on test",
        body_html=body,
        pill_html=demo_video.pill("● LIVE TABPFN-4"),
        footer_center="DOOR 03b · MDQO GATE-7 DERIVATIVES DESK MONITOR",
    )


def build_deck_html(chart1_png: Path, chart2_png: Path) -> str:
    """Build the self-contained six-scene HTML deck (charts embedded as data URIs)."""
    for path in (chart1_png, chart2_png):
        if not Path(path).is_file():
            raise FileNotFoundError("Missing chart image: %s" % path)
    sections = [_hero_scene(SCENE_COUNT), _dataset_scene(SCENE_COUNT), _engine_scene(SCENE_COUNT)]
    sections.extend(_chart_scenes(SCENE_COUNT, Path(chart1_png), Path(chart2_png)))
    sections.append(_limits_scene(SCENE_COUNT))
    return demo_video.deck_html("Door 03b — MDQO Gate-7 Derivatives Desk Monitor", sections, css_extra=EXTRA_CSS)


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------


def record_video(
    *,
    out_path: Path,
    metrics_path: Path,
    script_path: Path,
    chart1_path: Path,
    chart2_path: Path,
    voice: str,
    speed: float,
    work_dir: Path,
    model_dir: Optional[Path] = None,
    hex_check: bool = True,
) -> Dict[str, Any]:
    load_live_metrics(metrics_path, DEFAULT_CACHE)
    scenes = load_script_scenes(script_path)
    deck = build_deck_html(chart1_path, chart2_path)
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
    parser.add_argument("--script", default=str(DEFAULT_SCRIPT), help="VIDEO_SCRIPT.md path.")
    parser.add_argument("--chart1", default=str(DEFAULT_CHART_1), help="Chart 1 PNG (gate7_veto_and_uncertainty.png).")
    parser.add_argument("--chart2", default=str(DEFAULT_CHART_2), help="Chart 2 PNG (regime_state_size_cap.png).")


def main(argv: Optional[Sequence[str]] = None) -> int:
    return demo_video.run_video_cli(
        door_label="Door 03b",
        description="Record the Door 03b demo video from committed live metrics and KC Terminal charts.",
        default_out=DEFAULT_OUT,
        scene_labels=SCENE_LABELS,
        record_fn=record_video,
        door_arguments=_add_door_arguments,
        door_kwargs=lambda args: {
            "metrics_path": Path(args.metrics),
            "script_path": Path(args.script),
            "chart1_path": Path(args.chart1),
            "chart2_path": Path(args.chart2),
        },
        argv=argv,
    )


if __name__ == "__main__":
    sys.exit(main())
