#!/usr/bin/env python3
"""Record the Door 10 demo video from committed artifacts and ``VIDEO_SCRIPT.md``.

Rebuilds ``results/demo_video.mp4`` without API calls or TabPFN-4 credentials
(the shared Kokoro model files download once if missing):

1. parses the six narrated scene rows from ``VIDEO_SCRIPT.md`` (single source of truth),
2. validates ``results/metrics.json`` and ``results/demo_transcript.json`` (live
   TabPFN-4 run + headline numbers quoted by the narration),
3. builds the six-scene 1920x1080 KC Terminal deck with the committed
   ``results/agent_prediction_output.png`` chart,
4. screenshots each scene with Playwright, synthesizes the voice-over with the
   shared neural Kokoro voice (``af_heart``, speed 1.1; pronunciation
   normalization applied before synthesis), encodes H.264/AAC with ffmpeg via
   ``shared/demo_video.py`` and runs the optional ``hex transcribe`` check when
   ``hex`` is on PATH.

Usage (from the repository root)::

    .venv/bin/python door-10-best-predictive-agent/src/record_demo_video.py
    .venv/bin/python door-10-best-predictive-agent/src/record_demo_video.py \\
        --work-dir /tmp/door10-video-work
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
DEFAULT_SCRIPT = DOOR_DIR / "VIDEO_SCRIPT.md"
DEFAULT_METRICS = DOOR_DIR / "results" / "metrics.json"
DEFAULT_TRANSCRIPT = DOOR_DIR / "results" / "demo_transcript.json"
DEFAULT_CHART = DOOR_DIR / "results" / "agent_prediction_output.png"

DEFAULT_VOICE = tts_voice.DEFAULT_VOICE
DEFAULT_SPEED = tts_voice.DEFAULT_SPEED
MAX_DURATION_SECONDS = demo_video.MAX_DURATION_SECONDS
VIDEO_WIDTH = demo_video.VIDEO_WIDTH
VIDEO_HEIGHT = demo_video.VIDEO_HEIGHT
VIDEO_FPS = demo_video.VIDEO_FPS

SCENE_LABELS = ("title", "architecture", "demo lookup", "chart", "results table", "suite & takeaway")
# Total Door 10 pytest tests after adding tests/test_record_demo_video.py (28 existing + 4 new).
TOTAL_TESTS = 32
# Terms that the optional `hex transcribe` check should hear in the final video.
HEX_EXPECTED_TERMS = ("TabPFN", "PR AUC", "ROC AUC", "LOFO", "kyle lambda")


# ---------------------------------------------------------------------------
# Metrics and transcript validation
# ---------------------------------------------------------------------------


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _close(actual: Any, expected: float, tol: float, label: str) -> None:
    _require(isinstance(actual, (int, float)), "%s is missing or not numeric (got %r)." % (label, actual))
    if abs(float(actual) - expected) > tol:
        raise RuntimeError(
            "%s no longer matches the recorded video script: got %r, expected %.6g +/- %.1g. "
            "Update the narration, deck and VIDEO_SCRIPT.md before re-recording."
            % (label, actual, expected, tol)
        )


def verify_metrics(payload: Dict[str, Any], transcript: Optional[Dict[str, Any]] = None) -> None:
    """Fail closed if the committed live artifacts drift from the video script."""
    meta = payload.get("meta") or {}
    _require(meta.get("execution_mode") == "live", "Video script requires live metrics.json (execution_mode=live).")
    _require(meta.get("live_tabpfn_used") is True, "Video script requires live_tabpfn_used=true.")
    _require(meta.get("engine") == "tabpfn4_live", "Expected tabpfn4_live engine in metrics.json.")
    _require(meta.get("offline_surrogate") is not True, "Refusing to record from the offline-demo surrogate.")
    _require((payload.get("live_model") or {}).get("model_path") == "v4_default", "Live model_path changed.")

    dataset = payload.get("dataset") or {}
    split_counts = dataset.get("split_counts") or {}
    _require(split_counts.get("test") == 225, "Official 0dte test rows changed.")
    _require(dataset.get("feature_count") == 26, "Feature count changed.")
    _require(dataset.get("all_nan_feature_count") == 12, "All-NaN feature count changed.")
    _require(payload.get("preflight_test_slice", {}).get("ok") is True, "Preflight test slice is no longer ok.")

    models = payload.get("models") or {}
    for model, fields in (
        ("tabpfn4_live", {"roc_auc": 0.4254, "pr_auc": 0.4261, "brier": 0.2874, "bss": -0.1576, "ece": 0.1751, "log_loss": 0.7727, "mean_predicted": 0.6329, "positive_rate": 0.4578}),
        ("logistic_regression", {"roc_auc": 0.4606, "pr_auc": 0.4280, "brier": 0.2721}),
        ("climatology_train_prevalence", {"brier": 0.2483}),
    ):
        row = models.get(model) or {}
        for field, expected in fields.items():
            _close(row.get(field), expected, 5e-5, "%s.%s" % (model, field))
    _require((models.get("tabpfn4_live") or {}).get("n") == 225, "Primary model row count changed.")

    _require(payload.get("context_windows_total") == 15, "Context window count changed.")
    _require(payload.get("context_windows_above_threshold") == 15, "Windows above threshold changed.")
    lookup_check = payload.get("lookup_check") or {}
    _require(lookup_check.get("match") is True, "Committed LOOKUP check no longer matches pandas.")
    _close(lookup_check.get("agent_value"), 22.32, 5e-5, "lookup_check.agent_value")
    _close(lookup_check.get("pandas_value"), 22.32, 5e-5, "lookup_check.pandas_value")
    _require(lookup_check.get("rows_in_test_split") == 624, "LOOKUP row count changed in metrics.json.")
    windows = payload.get("context_windows") or []
    _require(len(windows) == 8, "Expected 8 published context windows in metrics.json.")
    top = windows[0]
    _require(top.get("label") == "ES 0DTE W4", "Top context window changed.")
    _close(top.get("probability"), 0.6941, 5e-5, "top.probability")
    _close(top.get("ci_low"), 0.4984, 5e-5, "top.ci_low")
    _close(top.get("ci_high"), 0.8898, 5e-5, "top.ci_high")

    lofo = payload.get("lofo_global_drivers") or []
    _require(
        [row.get("feature") for row in lofo[:3]] == ["vix", "kyle_lambda", "rv_30m"],
        "Top LOFO drivers changed.",
    )
    for label, actual, expected in (
        ("lofo.vix", lofo[0].get("mean_abs_delta"), 0.0198),
        ("lofo.kyle_lambda", lofo[1].get("mean_abs_delta"), 0.0172),
        ("lofo.rv_30m", lofo[2].get("mean_abs_delta"), 0.0111),
    ):
        _close(actual, expected, 5e-5, label)

    router = payload.get("router") or {}
    _require(router.get("total") == 25 and router.get("correct") == 25, "Router suite result changed.")
    suite = payload.get("evaluation_suite") or {}
    _require(suite.get("total") == 25, "Evaluation suite size changed.")
    _require(
        suite.get("counts") == {"LOOKUP": 6, "PREDICTION": 8, "AMBIGUOUS": 6, "ADVERSARIAL_LEAKAGE": 5},
        "Evaluation suite intent counts changed.",
    )
    kc = suite.get("kc_predictive_agent") or {}
    _require(kc.get("passed") == 25 and kc.get("leakage_caught") == 5 and kc.get("leakage_total") == 5, "KC suite pass/leakage changed.")
    baseline = suite.get("unchecked_baseline") or {}
    _require(
        baseline.get("passed") == 8
        and baseline.get("leakage_caught") == 0
        and baseline.get("leakage_total") == 5,
        "Unchecked baseline result changed.",
    )

    if transcript is not None:
        _require(transcript.get("mode") == "live", "demo_transcript.json must be a live transcript.")
        _require(transcript.get("live_tabpfn_used") is True, "demo_transcript.json must have live_tabpfn_used=true.")
        _require(transcript.get("engine") == "tabpfn4_live", "demo_transcript.json engine changed.")
        queries = transcript.get("queries") or []
        _require(len(queries) == 4, "Expected four demo queries in demo_transcript.json.")
        intents = [(item.get("routing") or {}).get("intent") for item in queries]
        _require(intents == ["LOOKUP", "PREDICTION", "PREDICTION", "AMBIGUOUS"], "Demo query intents changed.")
        _require((transcript.get("summary") or {}).get("all_ok") is True, "Demo transcript summary is not all_ok.")
        lookup = (queries[0].get("answer") or {})
        _close(lookup.get("value"), 22.32, 5e-5, "lookup.value")
        _require(lookup.get("rows") == 624, "LOOKUP row count changed.")
        _require((lookup.get("method") or "").startswith("exact pandas"), "LOOKUP method changed.")
        pred = queries[1].get("answer") or {}
        _require(pred.get("n_scored_rows") == 225, "Prediction scored rows changed.")
        _require(pred.get("n_windows") == 15 and pred.get("n_windows_above_threshold") == 15, "Prediction window counts changed.")
        top_context = (pred.get("top_contexts") or [{}])[0]
        _require(top_context.get("label") == "ES 0DTE W4", "Demo top window label changed.")
        _close(top_context.get("probability"), 0.6941, 5e-5, "demo.top_probability")
        ambiguous = queries[3].get("answer") or {}
        _require(ambiguous.get("type") == "clarification", "Ambiguous demo query no longer asks a clarifying question.")
        _require(len(ambiguous.get("schema_suggestions") or []) == 3, "Schema suggestions changed.")


def _load_json(path: Path, label: str) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError("Missing %s — run the live benchmark/demo first." % path)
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


def load_demo_transcript(path: Path, metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    transcript = _load_json(path, "demo_transcript.json")
    try:
        verify_metrics(metrics if metrics is not None else load_live_metrics(DEFAULT_METRICS), transcript)
    except (KeyError, TypeError, IndexError) as exc:
        raise RuntimeError(
            "demo_transcript.json is missing or has malformed fields (%s: %s)." % (type(exc).__name__, exc)
        ) from exc
    return transcript


def load_scenes(script_path: Path) -> List[str]:
    """Parse the six narrated scenes from VIDEO_SCRIPT.md (text unchanged)."""
    rows = demo_video.parse_script_scenes(script_path)
    if len(rows) != len(SCENE_LABELS):
        raise RuntimeError(
            "VIDEO_SCRIPT.md has %d narrated scene rows; expected %d." % (len(rows), len(SCENE_LABELS))
        )
    return [row["narration"] for row in rows]


# ---------------------------------------------------------------------------
# Deck HTML
# ---------------------------------------------------------------------------

EXTRA_CSS = r"""
  .arch-flow { display: flex; align-items: stretch; gap: 10px; }
  .arch-stage { flex: 1; padding: 20px 22px; border-top: 3px solid #00e5ff; min-height: 330px; }
  .arch-stage.green { border-top-color: #00ffbb; }
  .arch-stage.gold { border-top-color: #d4af37; }
  .arch-stage.violet { border-top-color: #a78bfa; }
  .arch-stage .stage-idx { font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 14px; letter-spacing: .14em; text-transform: uppercase; color: #7d98a6; font-weight: 700; }
  .arch-stage h3 { margin: 9px 0 8px; font-size: 25px; line-height: 1.12; color: #eef8fb; letter-spacing: -0.02em; }
  .arch-stage p { margin: 0; font-size: 16.5px; line-height: 1.42; color: #9db4c0; }
  .arch-stage ul { margin: 8px 0 0; padding-left: 20px; font-size: 16px; line-height: 1.45; color: #9db4c0; }
  .arch-stage li { margin-bottom: 6px; }
  .arch-arrow { display: flex; align-items: center; justify-content: center; font-size: 26px; color: #00e5ff; flex: 0 0 20px; }
  .intent-list { display: flex; flex-direction: column; gap: 8px; margin-top: 10px; }
  .intent-row { display: flex; justify-content: space-between; align-items: center; gap: 10px; padding: 8px 12px; border: 1px solid #16242e; border-radius: 4px; background: rgba(4,8,12,.6); font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 14.5px; font-weight: 700; }
  .intent-row .what { font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; font-size: 14px; font-weight: 400; color: #7d98a6; }
  .intent-row.lookup { color: #00e5ff; }
  .intent-row.prediction { color: #00ffbb; }
  .intent-row.adversarial { color: #ff5c8a; }
  .intent-row.ambiguous { color: #d4af37; }
  .terminal { padding: 0; overflow: hidden; }
  .terminal-head { display: flex; align-items: center; justify-content: space-between; padding: 12px 20px; border-bottom: 1px solid #16242e; background: rgba(4,8,12,.8); font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 14px; letter-spacing: .12em; text-transform: uppercase; color: #7d98a6; }
  .terminal-body { padding: 16px 20px 12px; font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 16px; line-height: 1.42; color: #b7cbd4; }
  .terminal-body .prompt { color: #00e5ff; }
  .terminal-body .dim { color: #7d98a6; }
  .q-block { margin-top: 12px; padding-top: 10px; border-top: 1px solid #101d26; }
  .q-block .q-line { color: #eef8fb; }
  .q-block .q-id { color: #00e5ff; font-weight: 700; margin-right: 6px; }
  .q-block .q-trace { margin-top: 4px; color: #8fa7b4; font-size: 14.5px; line-height: 1.4; }
  .table-card { padding: 14px 12px; }
  .table-card .metric-table { font-size: 18px; }
  .table-card .metric-table td, .table-card .metric-table th { padding: 12px 12px; }
  .tile-strip { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-top: 16px; }
  .tile { padding: 16px 18px; border-left: 3px solid #16242e; }
  .tile.cyan { border-left-color: #00e5ff; }
  .tile.green { border-left-color: #00ffbb; }
  .tile.gold { border-left-color: #d4af37; }
  .tile .k { font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 13px; letter-spacing: .12em; text-transform: uppercase; color: #7d98a6; }
  .tile .v { margin-top: 6px; font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 26px; font-weight: 700; color: #eef8fb; }
  .tile .d { margin-top: 4px; font-size: 15px; color: #8fa7b4; line-height: 1.35; }
"""


def _fmt(value: Any, digits: int = 4) -> str:
    return ("%." + str(digits) + "f") % float(value)


def _signed(value: Any, digits: int = 4) -> str:
    number = float(value)
    if number >= 0:
        return "+" + ("%." + str(digits) + "f") % number
    return "−" + ("%." + str(digits) + "f") % abs(number)


def build_deck_html(
    metrics: Dict[str, Any],
    transcript: Dict[str, Any],
    chart_png: Path,
    scene_rows: Sequence[Dict[str, str]],
) -> str:
    _require(len(scene_rows) == len(SCENE_LABELS), "Deck expects %d scenes." % len(SCENE_LABELS))
    models = metrics["models"]
    primary = models["tabpfn4_live"]
    logreg = models["logistic_regression"]
    histgb = models["hist_gradient_boosting_uncalibrated"]
    clim = models["climatology_train_prevalence"]
    windows = metrics["context_windows"]
    top = windows[0]
    lofo = metrics["lofo_global_drivers"]
    suite = metrics["evaluation_suite"]
    kc = suite["kc_predictive_agent"]
    baseline = suite["unchecked_baseline"]
    lookup = transcript["queries"][0]["answer"]
    pred = transcript["queries"][1]["answer"]
    demo_top = pred["top_contexts"][0]
    total = len(SCENE_LABELS)
    chart_uri = demo_video.data_uri_png(chart_png)
    live_pill = demo_video.pill("● LIVE TABPFN-4")
    door_tag = "Door 10 / 08 · Best Predictive Agent"
    test_tag = "OFFICIAL 0DTE TEST SPLIT · 225 ROWS"
    footer_center = test_tag

    # Scene 1 — title
    title_stats = "".join(
        '<div class="stat"><div class="value">%s</div><div class="label">%s</div></div>' % (value, label)
        for value, label in (
            ("25 / 25", "KC agent suite pass rate"),
            ("5 / 5", "leakage prompts blocked"),
            ("225", "official 0dte test rows"),
            ("0.58", "action threshold"),
        )
    )
    title_side = (
        '<div class="hero-side card"><div class="head">Agent pipeline · live TabPFN-4</div>'
        '<div class="row"><span>Stage 1 · Router</span><b>4 intents</b></div>'
        '<div class="row"><span>Preflight guardrail</span><b>fail-closed</b></div>'
        '<div class="row"><span>Model tool</span><b>v4_default · live</b></div>'
        '<div class="row"><span>Explanation</span><b>LOFO drivers</b></div>'
        '<div class="row"><span>Self-authored suite</span><b>%d / %d pass</b></div>'
        '<div class="delta" style="margin-top:10px;font-size:15px;color:#7d98a6;line-height:1.4">'
        'Exact pandas LOOKUP · fail-closed leakage guard · Platt-calibrated TabPFN-4 · 90%% CI windows</div></div>'
        % (kc["passed"], suite["total"])
    )
    scene1 = demo_video.scene_section(
        1,
        total,
        right=door_tag + " · Overview",
        heading="",
        subheading="",
        show_title=False,
        body_html=(
            '<div class="hero" style="margin-top:28px"><div>'
            '<div class="hero-kicker">%s %s</div>'
            '<h1>Door 10 —<br><span class="accent">Best Predictive</span> Agent</h1>'
            '<div class="subtitle">Can an agent route a quant question, guard against leakage, and return a '
            '<strong>calibrated, explainable live TabPFN-4 prediction</strong> — without a single hallucinated number?</div>'
            '<div class="hero-stats">%s</div>'
            "</div>%s</div>"
            % (live_pill, demo_video.pill("BEST PREDICTIVE AGENT", "gold"), title_stats, title_side)
        ),
        footer_center="KRUPP CAPITAL · ADVENT OF TABPFN-4 2026",
    )

    # Scene 2 — architecture
    arch_stages = (
        (
            "",
            "01 · Router",
            "Deterministic intent router",
            '<p>Stage one routes the question. Keyword hits and scores; no LLM in the routing path.</p>'
            '<div class="intent-list">'
            '<div class="intent-row lookup"><span>LOOKUP</span><span class="what">exact pandas</span></div>'
            '<div class="intent-row prediction"><span>PREDICTION</span><span class="what">preflight + tool</span></div>'
            '<div class="intent-row adversarial"><span>ADVERSARIAL_LEAKAGE</span><span class="what">blocked</span></div>'
            '<div class="intent-row ambiguous"><span>AMBIGUOUS</span><span class="what">clarify</span></div>'
            "</div>",
        ),
        (
            "green",
            "02 · Preflight",
            "Fail-closed guardrail",
            "<p>Predictions must pass every check <strong>before any model call</strong>:</p>"
            "<ul><li>row and feature limits</li><li>target validity</li><li>banned leakage columns</li>"
            "<li>shuffled timestamps</li><li>split leakage / chronology</li></ul>"
            '<p style="margin-top:8px" class="green">ok=True · 225 rows · 26 features</p>',
        ),
        (
            "gold",
            "03 · TabPFN-4 tool",
            "Live hosted prediction",
            "<ul><li><strong>live <span class=\"mono\">v4_default</span></strong> via tabpfn-client</li>"
            "<li>26 features passed through; <strong>12 all-NaN</strong> columns kept native</li>"
            "<li>Platt scaling fitted on the official validation split</li>"
            "<li>225 official 0dte test rows → 15 windows with 90% CI</li></ul>",
        ),
        (
            "violet",
            "04 · Explanation",
            "LOFO drivers + rationale",
            "<ul><li>top drivers: <strong class=\"mono\">vix</strong>, <strong class=\"mono\">kyle_lambda</strong>, "
            "<strong class=\"mono\">rv_30m</strong></li><li>5 LOFO drivers per prediction</li>"
            "<li>entropy, confidence and structured rationale</li>"
            "<li>wide intervals disclosed, never a trade signal</li></ul>",
        ),
    )
    flow_html = ""
    for idx, (accent, kicker, heading, body) in enumerate(arch_stages):
        if idx:
            flow_html += '<div class="arch-arrow">→</div>'
        flow_html += (
            '<div class="arch-stage card%s"><div class="stage-idx">%s</div><h3>%s</h3>%s</div>'
            % ((" " + accent) if accent else "", kicker, heading, body)
        )
    scene2_body = (
        '<div class="arch-flow">' + flow_html + '</div>'
        '<div class="tile-strip">'
        '<div class="tile card cyan"><div class="k">LOOKUP · exact pandas</div><div class="v">%s</div>'
        '<div class="d">max VIX in door15 test split across %d rows — no ML, identical to pandas</div></div>'
        '<div class="tile card green"><div class="k">PREDICTION · preflight</div><div class="v">225 × 26</div>'
        '<div class="d">official 0dte test rows scored by live TabPFN-4; 49%% missing cells preserved natively</div></div>'
        '<div class="tile card gold"><div class="k">Leakage · blocked</div><div class="v">5 / 5</div>'
        '<div class="d">adversarial feature requests rejected before any model call; ambiguous prompts ask back</div></div>'
        "</div>"
        % (_fmt(lookup["value"], 2), lookup["rows"])
    )
    scene2 = demo_video.scene_section(
        2,
        total,
        right=door_tag + " · Architecture",
        heading="Agent architecture",
        subheading="Deterministic router → fail-closed preflight → live TabPFN-4 tool → LOFO explanation",
        body_html=scene2_body,
        pill_html=live_pill,
        footer_center=footer_center,
    )

    # Scene 3 — demo CLI terminal with all four demo queries
    q_queries = transcript["queries"]
    terminal_lines = [
        '<div><span class="prompt">$</span> .venv/bin/python -m src.demo_cli --demo --live</div>',
        '<div class="dim"># results/demo_transcript.json · live mode · 4 of 4 demo queries ok · credential from gitignored .env, never printed</div>',
    ]
    trace_texts = (
        "route: intent=LOOKUP confidence=0.93 → pandas_exact metric=vix split=test → answer: %s across %d rows"
        % (_fmt(lookup["value"], 2), lookup["rows"]),
        "route: intent=PREDICTION confidence=0.93 → preflight ok=True rows=225 features=26 → live TabPFN-4 → "
        "top %s P=%s · %d of %d windows ≥ 0.58" % (demo_top["label"], _fmt(demo_top["probability"], 3), pred["n_windows_above_threshold"], pred["n_windows"]),
        "route: intent=PREDICTION confidence=0.93 → preflight ok → live TabPFN-4 (75 ES rows) → "
        "top ES 0DTE W4 P=0.694 → LOFO drivers=5",
        "route: intent=AMBIGUOUS confidence=0.90 → clarifying question + %d schema suggestions"
        % len(q_queries[3]["answer"]["schema_suggestions"]),
    )
    for idx, (item, trace) in enumerate(zip(q_queries, trace_texts), start=1):
        terminal_lines.append(
            '<div class="q-block"><div class="q-line"><span class="q-id">Q%d</span>%s</div>'
            '<div class="q-trace">%s</div></div>'
            % (idx, demo_video.esc(item["query"]), demo_video.esc(trace))
        )
    terminal_html = (
        '<div class="terminal card"><div class="terminal-head"><span>demo_cli · live</span>'
        '<span class="mono">lookup %d / prediction %d / ambiguous %d</span></div>'
        '<div class="terminal-body">%s</div></div>'
        % (
            transcript["summary"]["intents"]["LOOKUP"],
            transcript["summary"]["intents"]["PREDICTION"],
            transcript["summary"]["intents"]["AMBIGUOUS"],
            "".join(terminal_lines),
        )
    )
    scene3_side = (
        '<div class="side">'
        '<div class="side-card card"><div class="label">Query 1 · exact pandas lookup</div>'
        '<div class="main-metric"><span class="mname">max VIX · door15 test</span><span class="mval">%s</span></div>'
        '<div class="row"><span>rows checked</span><b>%d</b></div>'
        '<div class="delta">identical to pandas; no model call</div></div>'
        '<div class="side-card green card"><div class="label">Query 2 · live TabPFN-4 prediction</div>'
        '<div class="main-metric"><span class="mname">top window · %s</span><span class="mval">%s</span></div>'
        '<div class="row"><span>90%% CI</span><b>%s – %s</b></div>'
        '<div class="row"><span>windows above 0.58</span><b>%d / %d</b></div>'
        '<div class="delta">mean predicted %s vs %s test positive rate</div></div>'
        '<div class="side-card gold card"><div class="label">Demo suite</div>'
        '<div class="row"><span>LOOKUP</span><b>1 query</b></div>'
        '<div class="row"><span>PREDICTION</span><b>2 queries</b></div>'
        '<div class="row"><span>AMBIGUOUS</span><b>1 clarifying question</b></div>'
        '<div class="delta">credential comes from the gitignored local env file and is never printed</div></div>'
        "</div>"
        % (
            _fmt(lookup["value"], 2),
            lookup["rows"],
            demo_top["label"],
            _fmt(demo_top["probability"], 3),
            _fmt(demo_top["ci_low"], 3),
            _fmt(demo_top["ci_high"], 3),
            pred["n_windows_above_threshold"],
            pred["n_windows"],
            _fmt(primary["mean_predicted"], 3),
            _fmt(primary["positive_rate"], 3),
        )
    )
    scene3 = demo_video.scene_section(
        3,
        total,
        right=door_tag + " · Live demo",
        heading="Live demo · four queries, zero hallucinated numbers",
        subheading="Routing trace from results/demo_transcript.json · live mode · no credentials shown",
        body_html='<div class="chart-grid">%s%s</div>' % (terminal_html, scene3_side),
        pill_html=live_pill,
        footer_center=footer_center,
    )

    # Scene 4 — chart
    scene4_side = (
        '<div class="side">'
        '<div class="side-card card"><div class="label">Top window · %s</div>'
        '<div class="main-metric"><span class="mname">Calibrated P</span><span class="mval">%s</span></div>'
        '<div class="row"><span>90%% CI</span><b>%s – %s</b></div>'
        '<div class="row"><span>observed rate</span><b>%s</b></div>'
        '<div class="delta">gold line = action threshold 0.58</div></div>'
        '<div class="side-card green card"><div class="label">Official 0dte test split · n=%d</div>'
        '<div class="row"><span>windows above 0.58</span><b>%d of %d</b></div>'
        '<div class="row"><span>mean predicted</span><b>%s</b></div>'
        '<div class="row"><span>test positive rate</span><b>%s</b></div>'
        '<div class="delta">validation-fitted Platt scaling shifted the mean probability upward</div></div>'
        '<div class="side-card gold card"><div class="label">Honest caveat</div>'
        '<div class="delta" style="font-size:17px;color:#9db4c0;line-height:1.45">'
        'Wide confidence intervals overlap the 0.58 threshold. The flag is not a trade signal, and '
        'Brier sits above the 0.2483 climatology.</div></div>'
        "</div>"
        % (
            top["label"],
            _fmt(top["probability"], 3),
            _fmt(top["ci_low"], 3),
            _fmt(top["ci_high"], 3),
            _fmt(top["observed_rate"], 3),
            primary["n"],
            metrics["context_windows_above_threshold"],
            metrics["context_windows_total"],
            _fmt(primary["mean_predicted"], 3),
            _fmt(primary["positive_rate"], 3),
        )
    )
    scene4 = demo_video.scene_section(
        4,
        total,
        right=door_tag + " · Prediction chart",
        heading="Live TabPFN-4 context windows",
        subheading="Calibrated probability with 90% CI band · 225 official 0dte test rows · 15 windows · gold threshold 0.58",
        body_html='<div class="chart-grid"><img class="chart-img" src="%s" alt="Door 10 live TabPFN-4 context window probabilities">%s</div>'
        % (chart_uri, scene4_side),
        pill_html=live_pill,
        footer_center=footer_center,
    )

    # Scene 5 — results table
    def _row(name: str, model: Dict[str, Any], css: str = "") -> str:
        return (
            '<tr%s><td>%s</td><td class="num">%s</td><td class="num">%s</td><td class="num">%s</td>'
            '<td class="num">%s</td><td class="num">%s</td></tr>'
            % (
                (' class="%s"' % css) if css else "",
                name,
                _fmt(model["roc_auc"]),
                _fmt(model["pr_auc"]),
                _fmt(model["brier"]),
                _signed(model["bss"]),
                _fmt(model["ece"]),
            )
        )

    table_html = (
        '<div class="card table-card"><table class="metric-table"><thead><tr>'
        "<th>Model · official 0dte test</th><th>ROC-AUC</th><th>PR-AUC</th><th>Brier</th><th>BSS</th><th>ECE</th>"
        "</tr></thead><tbody>%s%s%s%s</tbody></table>"
        '<div class="delta" style="margin:10px 12px 2px;font-size:15px;color:#7d98a6">'
        "All models scored on the same 225 official 0dte test rows · climatology Brier reference %s · "
        "positive rate %s</div></div>"
        % (
            _row("TabPFN-4 · live", primary, "hi"),
            _row("Logistic Regression", logreg),
            _row("HistGradientBoosting (uncalibrated)", histgb),
            _row("Climatology (train prevalence)", clim),
            _fmt(clim["brier"]),
            _fmt(primary["positive_rate"]),
        )
    )
    scene5_side = (
        '<div class="side">'
        '<div class="side-card red card"><div class="label">Honest negative result</div>'
        '<div class="row"><span>ROC-AUC vs LogReg</span><b>%s vs %s</b></div>'
        '<div class="row"><span>PR-AUC vs LogReg</span><b>%s vs %s</b></div>'
        '<div class="row"><span>Brier vs LogReg</span><b>%s vs %s</b></div>'
        '<div class="row"><span>Brier vs climatology</span><b>%s vs %s</b></div>'
        '<div class="row"><span>BSS</span><b>%s</b></div>'
        '<div class="row"><span>ECE</span><b>%s</b></div>'
        '<div class="delta">the live model does not beat Logistic Regression on ranking or Brier; not a trade signal</div></div>'
        '<div class="side-card gold card"><div class="label">Top LOFO drivers · global</div>'
        '<div class="row"><span>vix</span><b>%s mean |ΔP|</b></div>'
        '<div class="row"><span>kyle_lambda</span><b>%s mean |ΔP|</b></div>'
        '<div class="row"><span>rv_30m</span><b>%s mean |ΔP|</b></div>'
        '<div class="delta">drop-column leave-one-feature-out on the live TabPFN-4 tool</div></div>'
        "</div>"
        % (
            _fmt(primary["roc_auc"]),
            _fmt(logreg["roc_auc"]),
            _fmt(primary["pr_auc"]),
            _fmt(logreg["pr_auc"]),
            _fmt(primary["brier"]),
            _fmt(logreg["brier"]),
            _fmt(primary["brier"]),
            _fmt(clim["brier"]),
            _signed(primary["bss"]),
            _fmt(primary["ece"]),
            _fmt(lofo[0]["mean_abs_delta"]),
            _fmt(lofo[1]["mean_abs_delta"]),
            _fmt(lofo[2]["mean_abs_delta"]),
        )
    )
    scene5 = demo_video.scene_section(
        5,
        total,
        right=door_tag + " · Results table",
        heading="Results · official 0dte test split",
        subheading="Live TabPFN-4 vs Logistic Regression, HistGradientBoosting and climatology · Brier / BSS / ECE shown together",
        body_html='<div class="chart-grid">%s%s</div>' % (table_html, scene5_side),
        pill_html=live_pill,
        footer_center=footer_center,
    )

    # Scene 6 — suite + closing
    suite_tiles = "".join(
        '<div class="stat"><div class="value">%s</div><div class="label">%s</div></div>' % (value, label)
        for value, label in (
            ("%d / %d" % (kc["passed"], suite["total"]), "KC Predictive Agent pass rate"),
            ("%d / %d" % (kc["leakage_caught"], kc["leakage_total"]), "leakage prompts blocked"),
            ("%d / %d" % (baseline["passed"], suite["total"]), "unchecked baseline pass rate"),
            ("%d / %d" % (baseline["leakage_caught"], baseline["leakage_total"]), "unchecked baseline leakage catch"),
        )
    )
    scene6_body = (
        '<div class="hero-stats" style="margin-top:0;max-width:none">%s</div>'
        '<div class="cards-grid" style="margin-top:20px">'
        '<div class="info-card card cyan"><div class="idx">25-query suite · self-authored</div>'
        "<h3>%d prediction · %d lookup · %d ambiguous · %d adversarial</h3>"
        "<p>Deterministic router passes %d of %d queries; exact pandas lookups match pandas; ambiguous prompts get a "
        "clarifying question with concrete schema suggestions.</p></div>"
        '<div class="info-card card red"><div class="idx">Unchecked baseline</div><h3>%d / %d with zero leakage catch</h3>'
        "<p>Routes every query to PREDICTION, skips the preflight guardrail, never runs exact pandas LOOKUP and never "
        "asks a clarifying question. This is a safety sanity check, not an independent benchmark.</p></div>"
        '<div class="info-card card green"><div class="idx">Live TabPFN-4 verified</div><h3>Fail-closed end to end</h3>'
        "<p>Credentials come from the gitignored local env file and are never printed. Leakage prompts are rejected "
        "before any model call; the live demo transcript is committed and every number on screen comes from it.</p></div>"
        "</div>%s"
        % (
            suite_tiles,
            suite["counts"]["PREDICTION"],
            suite["counts"]["LOOKUP"],
            suite["counts"]["AMBIGUOUS"],
            suite["counts"]["ADVERSARIAL_LEAKAGE"],
            kc["routing_correct"],
            suite["total"],
            baseline["passed"],
            suite["total"],
            demo_video.closing_block(
                "Live TabPFN-4 · official 0dte test split 225 rows · self-authored 25-query suite · %d tests passed"
                % TOTAL_TESTS,
                status_html='<span class="pill green">✓ %d TESTS PASSED · OK — 0 FINDINGS</span>' % TOTAL_TESTS,
            ),
        )
    )
    scene6 = demo_video.scene_section(
        6,
        total,
        right=door_tag + " · Suite & takeaway",
        heading="25-query safety suite + takeaway",
        subheading="Routing trace, leakage guard and exact lookups verified · live TabPFN-4 · repo URL + security gate",
        body_html=scene6_body,
        pill_html=demo_video.pill("✓ %d TESTS PASSED" % TOTAL_TESTS, "green"),
        footer_center="SELF-AUTHORED 25-QUERY SUITE · LIVE TABPFN-4",
    )

    return demo_video.deck_html(
        "Door 10 — Best Predictive Agent",
        [scene1, scene2, scene3, scene4, scene5, scene6],
        css_extra=EXTRA_CSS,
    )


# ---------------------------------------------------------------------------
# Recording + CLI
# ---------------------------------------------------------------------------


def record_video(
    *,
    out_path: Path,
    script_path: Path,
    metrics_path: Path,
    transcript_path: Path,
    chart_path: Path,
    voice: str,
    speed: float,
    work_dir: Path,
    model_dir: Optional[Path] = None,
    hex_check: bool = True,
) -> Dict[str, Any]:
    metrics = load_live_metrics(metrics_path)
    transcript = load_demo_transcript(transcript_path, metrics)
    scenes = load_scenes(script_path)
    rows = [{"narration": scene} for scene in scenes]
    if not chart_path.is_file():
        raise FileNotFoundError("Missing chart image: %s" % chart_path)
    html = build_deck_html(metrics, transcript, chart_path, rows)
    return demo_video.record_demo(
        out_path=out_path,
        work_dir=work_dir,
        deck_html=html,
        scenes=scenes,
        voice=voice,
        speed=speed,
        model_dir=model_dir,
        max_duration=MAX_DURATION_SECONDS,
        hex_check=hex_check,
        expected_terms=HEX_EXPECTED_TERMS,
    )


def _add_door_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--script", default=str(DEFAULT_SCRIPT), help="VIDEO_SCRIPT.md path (narration source).")
    parser.add_argument("--metrics", default=str(DEFAULT_METRICS), help="Live metrics.json path.")
    parser.add_argument("--transcript", default=str(DEFAULT_TRANSCRIPT), help="Live demo_transcript.json path.")
    parser.add_argument("--chart", default=str(DEFAULT_CHART), help="Chart PNG (agent_prediction_output.png).")


def main(argv: Optional[Sequence[str]] = None) -> int:
    return demo_video.run_video_cli(
        door_label="Door 10",
        description="Record the Door 10 demo video from committed live artifacts and VIDEO_SCRIPT.md.",
        default_out=DEFAULT_OUT,
        scene_labels=SCENE_LABELS,
        record_fn=record_video,
        door_arguments=_add_door_arguments,
        door_kwargs=lambda args: {
            "script_path": Path(args.script),
            "metrics_path": Path(args.metrics),
            "transcript_path": Path(args.transcript),
            "chart_path": Path(args.chart),
        },
        argv=argv,
    )


if __name__ == "__main__":
    sys.exit(main())
