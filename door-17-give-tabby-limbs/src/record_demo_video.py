#!/usr/bin/env python3
"""Record the Door 17 demo video from committed artifacts and VIDEO_SCRIPT.md.

Rebuilds ``results/demo_video.mp4`` without API calls or TabPFN-4 credentials
(the shared Kokoro model files download once if missing):

1. validates ``results/metrics.json``, ``results/timing.json`` and
   ``results/live_cache_meta.json`` (live TabPFN-4 run + narration numbers),
2. reads the seven narrated scenes from ``VIDEO_SCRIPT.md``,
3. builds the 1920x1080 KC Terminal deck with the two committed charts and the
   four-legged control-loop GIF,
4. screenshots each scene with Playwright (Chrome/Chromium, headless),
5. synthesizes the voice-over with the shared Kokoro-82M voice
   (``shared/tts_voice.py``, voice ``af_heart``, speed 1.1; natural pace),
6. assembles the synchronized 48 kHz voice track and encodes H.264/AAC with
   ffmpeg through ``shared/demo_video.py``; when the ``hex`` CLI is on PATH it
   also transcribes the final video and reports the expected terms.

Requirements: ``kokoro-onnx`` (``pip install kokoro-onnx``), ``ffmpeg`` +
``ffprobe`` on PATH, Playwright with Chrome or Chromium installed, and the
committed Door 17 artifacts under ``results/``.

Usage (from the repository root)::

    .venv/bin/python door-17-give-tabby-limbs/src/record_demo_video.py
    .venv/bin/python door-17-give-tabby-limbs/src/record_demo_video.py \\
        --work-dir /tmp/door17-video-work

The optional work directory keeps ``deck.html``, ``scene1.png``..``scene7.png``,
``scene1.wav``..``scene7.wav``, ``voice_track.wav``, ``timeline.json`` and
``transcript.txt`` for inspection; otherwise a temporary directory is used.
"""
from __future__ import annotations

import argparse
import base64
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
DEFAULT_METRICS = DOOR_DIR / "results" / "metrics.json"
DEFAULT_TIMING = DOOR_DIR / "results" / "timing.json"
DEFAULT_CACHE_META = DOOR_DIR / "results" / "live_cache_meta.json"
DEFAULT_SCRIPT = DOOR_DIR / "VIDEO_SCRIPT.md"
DEFAULT_CHART_1 = DOOR_DIR / "results" / "sim_surface_adaptation.png"
DEFAULT_CHART_2 = DOOR_DIR / "results" / "fall_warning_calibration.png"
DEFAULT_GIF = DOOR_DIR / "results" / "tabby_quadruped_control.gif"

DEFAULT_VOICE = tts_voice.DEFAULT_VOICE
DEFAULT_SPEED = tts_voice.DEFAULT_SPEED
MAX_DURATION_SECONDS = demo_video.MAX_DURATION_SECONDS
EXPECTED_SCENES = 7
# Terms that the optional `hex transcribe` check should hear in the final video.
HEX_EXPECTED_TERMS = ("TabPFN", "Ridge", "ECE", "test_gust_3100")

SCENE_LABELS = ("title", "dataset", "method", "chart 1", "chart 2", "replay", "takeaway")
FOOTER_LIVE = "● LIVE TABPFN-4 · verified_live: true"
FOOTER_CENTER = "OFFICIAL TEST SPLIT · 16 ICY EPISODES · 1,181 ROWS · 60 POSITIVES"


# ---------------------------------------------------------------------------
# Live metrics validation
# ---------------------------------------------------------------------------


def _close(actual: Any, expected: float, tol: float, label: str) -> None:
    if actual is None or not math.isfinite(float(actual)) or abs(float(actual) - expected) > tol:
        raise RuntimeError(
            "Door 17 artifacts no longer match the recorded video script at %s: got %r, expected %.6g +/- %.1g. "
            "Update the narration, deck and VIDEO_SCRIPT.md before re-recording."
            % (label, actual, expected, tol)
        )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def verify_metrics(payload: Dict[str, Any]) -> None:
    """Fail closed if the committed live metrics drift from the video script."""
    _require(payload.get("door") == 17, "Expected Door 17 metrics.json.")
    meta = payload.get("meta") or {}
    _require(meta.get("mode") == "live", "Video script requires live metrics.json (meta.mode=live).")
    _require(meta.get("verified_live") is True, "Video script requires meta.verified_live=true.")
    _require(meta.get("live_api_called") is True, "Video script requires meta.live_api_called=true.")
    _require(meta.get("tabpfn_model") == "v4_default", "Expected hosted model_path v4_default.")
    _require(meta.get("tabpfn_fit_mode") == "fit_with_cache", "Expected fit_mode fit_with_cache.")
    _require(meta.get("leaky_feature") == "z_future_5", "Expected leaky feature z_future_5.")
    _require(meta.get("test_episodes") == 16, "Expected 16 held-out icy test episodes.")
    _require(meta.get("test_rows") == 1181, "Expected 1,181 test rows.")
    _require(meta.get("test_positives") == 60, "Expected 60 test warning positives.")
    _require(meta.get("target_survival_steps") == 90.0, "Expected 90-step target.")
    _require(meta.get("fall_horizon_steps") == 10 and meta.get("fall_horizon_seconds") == 0.5, "Expected 0.5 s fall horizon.")
    _require(meta.get("gate_threshold") == 0.55, "Expected gate threshold 0.55.")
    _require(meta.get("control_hz") == 20, "Expected 20 Hz control loop.")

    gate = meta.get("data_gate") or {}
    _require(gate.get("status") == "passed", "Data gate did not pass.")
    _require(gate.get("rows") == 3685, "Expected 3,685 sensor rows.")
    _require(gate.get("split_counts") == {"train": 1516, "validation": 988, "test": 1181}, "Split row counts changed.")
    _require(gate.get("episode_counts") == {"train": 17, "validation": 12, "test": 16}, "Episode split counts changed.")
    _require(gate.get("positive_counts_by_split", {}).get("test") == 60, "Test warning positives changed.")

    context = meta.get("context") or {}
    _require(context.get("dry_rows") == 400, "Expected 400 dry context rows.")
    _require(context.get("ice_rows") == 200, "Expected 200 icy context rows.")
    _require(context.get("long_format_rows_few_shot") == 4800, "Expected 4,800 few-shot long rows.")
    _require(context.get("long_format_rows_zero_shot") == 3200, "Expected 3,200 zero-shot long rows.")
    _require(len(meta.get("feature_names") or []) == 30, "Expected 30 clean sensor channels.")

    decision = payload.get("decision") or {}
    _require(decision.get("winner") == "ridge_baseline", "Decision winner changed.")
    _require(decision.get("winner_label") == "Ridge baseline (dry + k=200 ice)", "Decision winner label changed.")
    _require(decision.get("leaky_arm_excluded") is True, "Leaky TRAP must be excluded.")
    _require(decision.get("excluded_arms") == ["leaky_future_trap"], "Excluded arms changed.")
    _close(decision.get("winner_mean_episode_reward"), 62.7526, 5e-4, "decision.winner_reward")
    _close(decision.get("winner_fall_rate_pct"), 31.25, 5e-2, "decision.winner_fall_rate")
    _close(decision.get("leaky_reward_uplift_vs_winner"), 14.423, 5e-3, "decision.leaky_uplift")
    _close(decision.get("leaky_fall_rate_delta_vs_winner"), -25.0, 5e-2, "decision.leaky_fall_delta")

    arms = payload.get("arms") or {}
    expected_arms = (
        ("unadapted_mlp", 55.3098, 79.625, 50.0, 0.106664, False, True),
        ("ridge_baseline", 62.7526, 80.0625, 31.25, 0.033051, False, True),
        ("tabpfn4_zero_shot", 42.7151, 71.0625, 50.0, 0.071446, False, True),
        ("tabpfn4_few_shot", 59.2644, 75.1875, 43.75, 0.003354, False, True),
        ("tabpfn4_gated", 59.1666, 75.1875, 43.75, 0.00431, False, True),
        ("leaky_future_trap", 77.1756, 97.1875, 6.25, 0.028918, True, False),
    )
    _require(set(arms) == {row[0] for row in expected_arms}, "Arm set changed in metrics.json.")
    for key, reward, surv, fall, mse, leaky, eligible in expected_arms:
        arm = arms[key]
        _require(arm.get("is_leaky_control") is leaky, "%s leaky flag changed." % key)
        _require(arm.get("eligible_for_decision") is eligible, "%s eligibility changed." % key)
        control = arm.get("control") or {}
        _close(control.get("mean_episode_reward"), reward, 5e-4, key + ".reward")
        _close(control.get("mean_survival_steps"), surv, 5e-3, key + ".survival_steps")
        _close(control.get("fall_rate_pct"), fall, 5e-2, key + ".fall_rate_pct")
        _close(control.get("action_mse"), mse, 5e-5, key + ".action_mse")

    warning = payload.get("warning") or {}
    _close(warning.get("brier"), 0.031323, 5e-5, "warning.brier")
    _close(warning.get("bss"), 0.36317, 5e-5, "warning.bss")
    _close(warning.get("ece_10"), 0.014902, 5e-5, "warning.ece_10")
    _close(warning.get("roc_auc"), 0.864377, 5e-5, "warning.roc_auc")
    _require(warning.get("test_rows") == 1181 and warning.get("test_positives") == 60, "Warning test counts changed.")
    _close(warning.get("gate_threshold"), 0.55, 1e-9, "warning.gate_threshold")
    _close((warning.get("raw") or {}).get("brier"), 0.060106, 5e-5, "warning.raw.brier")
    _close((warning.get("climatology") or {}).get("brier"), 0.049185, 5e-5, "warning.climatology.brier")
    _close(warning.get("climatology_positive_rate"), 0.019789, 5e-6, "warning.climatology_positive_rate")


def verify_timing(timing: Dict[str, Any], cache_meta: Dict[str, Any]) -> None:
    """Fail closed if live timing or cached GIF facts drift from the script."""
    _require(timing.get("mode") == "live", "timing.json is not the live run.")
    _require(timing.get("live_api") is True, "timing.json live_api must be true.")
    _require(timing.get("live_fit_calls") == 3, "Expected 3 live fit calls.")
    _require(timing.get("live_predict_calls") == 254, "Expected 254 live predict calls.")
    _close(timing.get("wall_clock_seconds"), 341.263, 1e-3, "timing.wall_clock_seconds")
    headline = timing.get("headline") or {}
    _close(headline.get("cold_fit_seconds"), 2.7886, 5e-4, "timing.headline.cold_fit_seconds")
    _close(headline.get("warm_predict_step_ms"), 1365.184, 5e-2, "timing.headline.warm_predict_step_ms")

    _require(cache_meta.get("mode") == "live", "live_cache_meta.json is not the live run.")
    _require(cache_meta.get("verified_live") is True, "live_cache_meta.json verified_live must be true.")
    _require(cache_meta.get("live_fit_calls") == 3, "cache meta fit calls changed.")
    _require(cache_meta.get("live_predict_calls") == 254, "cache meta predict calls changed.")
    _require(cache_meta.get("selected_gif_episode") == "test_gust_3100", "GIF episode changed.")
    _require(cache_meta.get("selected_gif_scenario") == "icy_gust_perturbation", "GIF scenario changed.")
    _require(cache_meta.get("selected_gif_seed") == 3100, "GIF seed changed.")
    _require(cache_meta.get("gif_unadapted_steps") == 34, "GIF unadapted steps changed.")
    _require(cache_meta.get("gif_unadapted_fell") is True, "GIF unadapted policy must fall.")
    _require(cache_meta.get("gif_adapted_steps") == 100, "GIF adapted steps changed.")
    _require(cache_meta.get("gif_adapted_fell") is False, "GIF adapted policy must survive.")
    _require(cache_meta.get("gif_gate_triggers") == 0, "GIF gate trigger count changed.")
    _close(cache_meta.get("gif_pfall_max"), 0.054475, 5e-5, "cache_meta.gif_pfall_max")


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


def load_live_timing(timing_path: Path, cache_meta_path: Path) -> Dict[str, Any]:
    timing = _load_json(timing_path, "timing.json")
    cache_meta = _load_json(cache_meta_path, "live_cache_meta.json")
    try:
        verify_timing(timing, cache_meta)
    except (KeyError, TypeError, IndexError) as exc:
        raise RuntimeError(
            "timing/cache metadata is missing or has malformed fields (%s: %s)." % (type(exc).__name__, exc)
        ) from exc
    return {"timing": timing, "cache_meta": cache_meta}


# ---------------------------------------------------------------------------
# Deck HTML
# ---------------------------------------------------------------------------

DECK_CSS = r"""
  .data-grid { display: grid; grid-template-columns: 1.12fr 1fr; gap: 22px; align-items: start; margin-top: 20px; }
  .stack { display: flex; flex-direction: column; gap: 16px; }
  .method-cards { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }
  .method-cards .info-card { min-height: 158px; padding: 18px 22px; }
  .method-cards .info-card h3 { font-size: 24px; margin: 9px 0 6px; }
  .method-cards .info-card p { font-size: 17px; line-height: 1.36; }
  .trap-tag { display: inline-block; padding: 2px 8px; margin-left: 6px; border: 1px solid rgba(255,0,85,.55); color: #ff5c8a; border-radius: 3px; font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 13px; letter-spacing: .08em; text-decoration: none; }
  .strike { text-decoration: line-through; color: #ff5c8a; }
  .replay-grid { display: grid; grid-template-columns: 1.55fr 1fr; gap: 26px; align-items: start; }
  .gif-frame { padding: 14px; background: #04080c; }
  .gif-frame img { display: block; width: 100%; height: auto; border-radius: 6px; }
  .win-banner { margin-top: 18px; padding: 16px 22px; display: flex; justify-content: space-between; align-items: center; gap: 18px; border-left: 3px solid #00ffbb; }
  .win-banner .big { font-size: 24px; color: #eef8fb; font-weight: 700; }
  .win-banner .small { margin-top: 4px; font-size: 16px; color: #8fa7b4; }
  .metric-strip { margin-bottom: 18px; }
"""


def _data_uri_image(path: Path, mime: str) -> str:
    if not path.is_file():
        raise FileNotFoundError("Missing image: %s" % path)
    return "data:%s;base64,%s" % (mime, base64.b64encode(path.read_bytes()).decode("ascii"))


def _footer_center(suffix: str = "") -> str:
    return FOOTER_CENTER + ((" · " + suffix) if suffix else "")


def _side_rows(rows: Sequence[Sequence[str]]) -> str:
    return "".join(
        '<div class="row"><span>%s</span><b%s>%s</b></div>' % (label, (' class="%s"' % cls) if cls else "", value)
        for label, value, cls in ((row[0], row[1], row[2] if len(row) > 2 else "") for row in rows)
    )


def _metric_line(name: str, value: str, cls: str = "") -> str:
    return (
        '<div class="main-metric"><span class="mname">%s</span>'
        '<span class="mval%s">%s</span></div>' % (name, (" " + cls) if cls else "", value)
    )


def build_deck_html(chart1_png: Path, chart2_png: Path, gif_path: Path) -> str:
    """Build the seven-scene 1920x1080 Door 17 deck with embedded artifacts."""
    chart1 = _data_uri_image(chart1_png, "image/png")
    chart2 = _data_uri_image(chart2_png, "image/png")
    gif = _data_uri_image(gif_path, "image/gif")
    total = EXPECTED_SCENES

    # Scene 1 — title
    title_body = (
        '<div class="hero">'
        "<div>"
        '<div class="hero-kicker">'
        + demo_video.pill("● LIVE TABPFN-4")
        + demo_video.pill("VERIFIED LIVE · 3 FITS · 254 PREDICTS", "green")
        + "</div>"
        '<h1>Door 17 —<br><span class="accent">Give Tabby</span> Limbs</h1>'
        '<div class="subtitle">Can hosted TabPFN-4 adapt a simulated <strong>8-joint quadruped</strong> from dry '
        "ground to <strong>icy</strong> terrain from a <strong>k=200 sensor context</strong>, predict all eight joint "
        "torques in one call, warn of a fall <strong>0.5 s ahead</strong>, and exclude a leaky future sensor?</div>"
        '<div class="hero-stats">'
        '<div class="stat"><div class="value">3,685</div><div class="label">sensor rows · 45 episodes</div></div>'
        '<div class="stat"><div class="value">30 → 8</div><div class="label">sensors → torques, one call</div></div>'
        '<div class="stat"><div class="value">16</div><div class="label">held-out icy test episodes</div></div>'
        '<div class="stat"><div class="value">0.031</div><div class="label">warning Brier · BSS +0.363</div></div>'
        "</div>"
        "</div>"
        '<div class="card hero-side">'
        '<div class="head">Verified live run · one guarded API run</div>'
        + _side_rows(
            [
                ("Mode", "live · v4_default", ""),
                ("Fit mode", "fit_with_cache", ""),
                ("Live API calls", "3 fits · 254 predicts", ""),
                ("Wall clock", "341.3 s", ""),
                ("Decision winner", "Ridge · 62.75 reward", ""),
                ("Leaky TRAP", "excluded", "red"),
            ]
        )
        + '<div class="delta" style="margin-top:12px;font-size:15px;color:#7d98a6;line-height:1.4;">'
        "Official test split: 16 icy episodes · 1,181 rows · 60 warning positives. MuJoCo Ant-v5 simulation.</div>"
        "</div>"
        "</div>"
    )
    s1 = demo_video.scene_section(
        1,
        total,
        right="Door 17 / 08 · Title",
        heading="Door 17 — Give Tabby Limbs",
        subheading="",
        body_html=title_body,
        show_title=False,
        footer_center=_footer_center("MUJOCO ANT-V5"),
        live_text=FOOTER_LIVE,
    )

    # Scene 2 — dataset
    splits_table = (
        '<table class="metric-table"><thead><tr><th>Split</th><th>Episodes</th><th>Rows</th>'
        "<th>Warning positives</th><th>Role</th></tr></thead><tbody>"
        '<tr class="hi"><td>Train</td><td class="num">17</td><td class="num">1,516</td>'
        '<td class="num">30</td><td>12 dry-floor + 5 icy adaptation (k=200 context)</td></tr>'
        '<tr><td>Validation</td><td class="num">12</td><td class="num">988</td>'
        '<td class="num">30</td><td>isotonic calibration of the warning classifier only</td></tr>'
        '<tr class="hi"><td>Test · icy</td><td class="num">16</td><td class="num">1,181</td>'
        '<td class="num">60</td><td>held out · never used for context, calibration or thresholds</td></tr>'
        "</tbody></table>"
    )
    dataset_body = (
        demo_video.metric_cards(
            [
                ("3,685", "rows · 45 MuJoCo Ant-v5 episodes"),
                ("30", "sensor channels · 18 core + 8 joint vel + 4 contacts"),
                ("8", "joint torques · tau_0..tau_7"),
                ("16", "icy test episodes · 1,181 rows · 60 positives"),
            ]
        )
        + '<div class="data-grid">'
        + splits_table
        + '<div class="stack">'
        + '<div class="info-card card cyan"><div class="idx">Inputs &amp; targets</div>'
        "<h3>30 sensors, 8 torques, 0.5 s label</h3>"
        "<p>30 clean channels: 18 core states, 8 joint velocities and 4 foot contacts. Targets are 8 joint torques "
        "(tau_0..tau_7) and the binary warning label <strong>fall_within_10_steps</strong> (10 steps at 20 Hz = 0.5 s).</p></div>"
        + '<div class="info-card card red"><div class="idx">Fail-closed data gate</div>'
        "<h3>Leakage guard rejects z_future_5</h3>"
        "<p>Schema, dtypes, 30 features, 8 torques, binary label, contiguous steps and episode-disjoint splits are "
        "checked before use. No future or leaky column is in the clean feature set.</p></div>"
        + "</div></div>"
    )
    s2 = demo_video.scene_section(
        2,
        total,
        right="Door 17 / 08 · Dataset",
        heading="Dataset · 30 sensor channels, 8 torques, 0.5 s fall label",
        subheading="quadruped_sensor_logs.parquet · self-contained simulated sensor log · strict episode separation",
        body_html=dataset_body,
        pill_html=demo_video.pill("● LIVE TABPFN-4"),
        footer_center=_footer_center("3,685 ROWS · 45 EPISODES"),
        live_text=FOOTER_LIVE,
    )

    # Scene 3 — method
    method_body = (
        '<div class="method-cards">'
        + "".join(
            '<div class="info-card card %s"><div class="idx">%s</div><h3>%s</h3><p>%s</p></div>'
            % (accent, kicker, heading, body)
            for accent, kicker, heading, body in (
                (
                    "cyan",
                    "01 · Torque adapter",
                    "30 sensors → 8 torques in ONE call",
                    "Each sensor row becomes 8 long-format rows with a joint one-hot (30 + 8 = 38 columns). One "
                    "TabPFN-4 predict call returns all 8 torques for every active state.",
                ),
                (
                    "green",
                    "02 · Few-shot context",
                    "400 dry + 200 ice → 4,800 rows",
                    "Zero-shot uses 400 dry rows (3,200 long rows). Few-shot adds a stratified k=200 icy context "
                    "(all 30 icy positives + 170 negatives). No gradient retraining.",
                ),
                (
                    "gold",
                    "03 · Live API",
                    "fit_mode fit_with_cache",
                    "Hosted TabPFN-4 v4_default: 3 cold fits and 254 cached predicts in 341.3 s. One guarded live run "
                    "after a fail-closed quota preflight (2,576,000 credits) and door-wide lock.",
                ),
                (
                    "violet",
                    "04 · Fall warning gate",
                    "0.5 s ahead · threshold 0.55",
                    "A separate classifier predicts a fall within 10 steps (20 Hz); isotonic calibration is fitted on "
                    "validation only. At P_fall ≥ 0.55 the gate applies a 10-step recovery crouch.",
                ),
                (
                    "red",
                    "05 · Leaky TRAP excluded",
                    '<span class="strike">z_future_5</span> rejected',
                    "The red-team control adds forbidden future torso height z_{t+5}. It is flagged "
                    "is_leaky_control: true, is not eligible for the decision rule and can never win.",
                ),
                (
                    "cyan",
                    "06 · Provenance",
                    "verified_live: true",
                    "Instrumented model and client counters agree: live_api_called true, live_fit_calls 3, "
                    "live_predict_calls 254, wall clock 341.3 s.",
                ),
            )
        )
        + "</div>"
        + '<div class="note card"><strong>Live-run provenance:</strong> one guarded live run after a fail-closed quota '
        "interruption · 3 cold fits · 254 cached predicts · 341.3 s wall clock · charts say “verified live” only "
        "when <span class=\"mono\">meta.verified_live = true</span>.</div>"
    )
    s3 = demo_video.scene_section(
        3,
        total,
        right="Door 17 / 08 · Method",
        heading="Method · one predict call for all eight torques",
        subheading="Hosted TabPFN-4 v4_default · fit_mode fit_with_cache · no gradient retraining · leaky trap excluded",
        body_html=method_body,
        pill_html=demo_video.pill("● LIVE TABPFN-4"),
        footer_center=_footer_center("30 SENSORS → 8 TORQUES"),
        live_text=FOOTER_LIVE,
    )

    # Scene 4 — chart 1
    chart1_side = (
        '<div class="side">'
        '<div class="side-card green card">'
        '<div class="label">Decision winner · clean arm · official test</div>'
        + _metric_line("Mean episode reward", "62.75")
        + _metric_line("Mean survival steps", "80.1")
        + _metric_line("Fall rate", "31.25%")
        + _metric_line("Action MSE", "0.0331")
        + '<div class="delta">Ridge baseline: 400 dry + 200 ice rows · gold target = 90 survival steps</div>'
        "</div>"
        '<div class="side-card gold card">'
        '<div class="label">Clean comparisons · test split</div>'
        + _side_rows(
            [
                ("Unadapted MLP", "55.31 · 50.0% falls", ""),
                ("TabPFN-4 zero-shot", "42.72 · 50.0% falls", ""),
                ("TabPFN-4 few-shot", "59.26 · 43.75% falls", ""),
                ("TabPFN-4 + gate", "59.17 · 43.75% falls", ""),
            ]
        )
        + '<div class="delta">Few-shot action MSE 0.003354 is the lowest, but closed-loop survival is not monotone in torque MSE.</div>'
        "</div>"
        '<div class="side-card red card">'
        '<div class="label">Leaky TRAP · excluded <span class="trap-tag">TRAP</span></div>'
        + _side_rows(
            [
                ("Reward", "77.18 (+14.42)", "red"),
                ("Fall rate", "6.25% (−25 pp)", "red"),
            ]
        )
        + '<div class="delta">Uses forbidden future torso height z_future_5 = z_{t+5}; guardrail excludes it from the decision rule.</div>'
        "</div>"
        "</div>"
    )
    chart1_body = (
        '<div class="chart-grid">'
        '<img class="chart-img" src="%s" alt="Door 17 surface adaptation live chart">' % chart1
        + chart1_side
        + "</div>"
    )
    s4 = demo_video.scene_section(
        4,
        total,
        right="Door 17 / 08 · Chart 1 — surface adaptation",
        heading="Chart 1 · Surface adaptation on held-out ice",
        subheading="16 icy test episodes · 1,181 rows · 6 arms · decision rule = highest clean mean episode reward · verified live",
        body_html=chart1_body,
        pill_html=demo_video.pill("● LIVE TABPFN-4"),
        footer_center=_footer_center("6 ARMS · 90-STEP TARGET"),
        live_text=FOOTER_LIVE,
    )

    # Scene 5 — chart 2
    chart2_strip = '<div class="metric-strip">' + demo_video.metric_cards(
        [
            ("0.0313", "Brier · raw 0.0601 → calibrated"),
            ("+0.363", "BSS vs train prevalence 0.0198"),
            ("0.0149", "ECE-10 · 10 equal-width bins"),
            ("2.79 s", "few-shot cold fit · fit_with_cache"),
            ("1365 ms", "warm cached step mean · median 1156 ms"),
        ],
        count_class="five",
    ) + "</div>"
    chart2_side = (
        '<div class="side">'
        '<div class="side-card green card">'
        '<div class="label">Warning metrics · official test (1,181 rows · 60 positives)</div>'
        + _metric_line("Brier", "0.0313")
        + _metric_line("BSS", "+0.363")
        + _metric_line("ECE-10", "0.0149")
        + _metric_line("ROC-AUC", "0.864")
        + '<div class="delta">Isotonic calibration fitted on validation only (988 rows, 30 positives); gate threshold 0.55.</div>'
        "</div>"
        '<div class="side-card gold card">'
        '<div class="label">Latency caveat · separate timing.json</div>'
        + _side_rows(
            [
                ("Cold fit", "2.79 s", ""),
                ("Warm cached step", "mean 1365 ms", ""),
                ("Warm cached step", "median 1156 ms", ""),
                ("Live calls", "3 fits · 254 predicts", ""),
            ]
        )
        + '<div class="delta">Warm step includes network round-trip and ≥ 1.15 s request pacing — NOT 20 Hz real-time serving.</div>'
        "</div>"
        "</div>"
    )
    chart2_body = (
        chart2_strip
        + '<div class="chart-grid">'
        + '<img class="chart-img" src="%s" alt="Door 17 fall warning calibration and cache latency chart">' % chart2
        + chart2_side
        + "</div>"
    )
    s5 = demo_video.scene_section(
        5,
        total,
        right="Door 17 / 08 · Chart 2 — fall warning & latency",
        heading="Chart 2 · 0.5 s fall warning & cached latency",
        subheading="Isotonic-calibrated warning on 1,181 test rows (60 positives) · wall-clock timing lives outside deterministic metrics",
        body_html=chart2_body,
        pill_html=demo_video.pill("● LIVE TABPFN-4"),
        footer_center=_footer_center("0.5 S WARNING · COLD FIT 2.79 S"),
        live_text=FOOTER_LIVE,
    )

    # Scene 6 — replay
    replay_side = (
        '<div class="side">'
        '<div class="side-card red card">'
        '<div class="label">Unadapted MLP · dry-trained</div>'
        + _metric_line("Falls at step", "34", "red")
        + _side_rows(
            [
                ("Survival steps", "34 / 100", ""),
                ("Outcome", "SLIP ON ICE", "red"),
            ]
        )
        + '<div class="delta">Dry-only MLP (1,200 dry rows) loses footing in the gust episode.</div>'
        "</div>"
        '<div class="side-card green card">'
        '<div class="label">TabPFN-4 few-shot + 0.5 s gate</div>'
        + _metric_line("Survives", "100 steps", "green")
        + _side_rows(
            [
                ("Gate crouch triggers", "0", ""),
                ("Max calibrated P_fall", "0.054", ""),
                ("Gate", "below 0.55", ""),
            ]
        )
        + '<div class="delta">No gate trigger in this episode; adapted controller stays up for all 100 steps.</div>'
        "</div>"
        "</div>"
    )
    replay_body = (
        '<div class="replay-grid">'
        '<div class="card gif-frame"><img src="%s" alt="Door 17 live-cache replay GIF: unadapted MLP slips vs TabPFN-4 few-shot with P_fall gauge"></div>' % gif
        + replay_side
        + "</div>"
        + '<div class="note card"><strong>Episode test_gust_3100 · icy_gust_perturbation · seed 3100</strong> — replay of '
        "committed actions and calibrated P_fall trace from <span class=\"mono\">results/live_cache.npz</span> "
        "(GIF: 100 frames × 70 ms = 7.0 s, 960×600 px).</div>"
    )
    s6 = demo_video.scene_section(
        6,
        total,
        right="Door 17 / 08 · Replay — test_gust_3100",
        heading="Replay · unadapted slip vs few-shot + gate",
        subheading="Episode test_gust_3100 · icy_gust_perturbation · replay from the committed live cache",
        body_html=replay_body,
        pill_html=demo_video.pill("VERIFIED LIVE", "green"),
        footer_center=_footer_center("REPLAY · TEST_GUST_3100"),
        live_text=FOOTER_LIVE,
    )

    # Scene 7 — takeaway
    closing_cards = demo_video.info_cards(
        [
            (
                "Few-shot torque control",
                "200 icy rows adapt 8 torques",
                "TabPFN-4 predicts all eight joint torques in one call with <strong>no gradient retraining</strong>; "
                "test action MSE falls from 0.071446 (zero-shot) to 0.003354 (few-shot).",
            ),
            (
                "Honest decision winner",
                "Ridge baseline · 62.75 reward",
                "Among clean arms the decision rule picks Ridge baseline (31.25% falls, 80.1 steps). Few-shot "
                "TabPFN-4 has the lowest torque MSE but 43.75% falls — survival is not monotone in action MSE.",
            ),
            (
                "Guardrail works",
                "Leaky TRAP excluded",
                "Forbidden z_future_5 lifts Ridge reward by +14.42 and cuts falls by 25 pp, yet it is flagged "
                "<strong>is_leaky_control: true</strong> and never eligible. Calibrated 0.5 s warning: Brier 0.031, BSS +0.363.",
            ),
        ],
        accents=["cyan", "green", "red"],
    )
    closing_body = (
        closing_cards
        + '<div class="card win-banner"><div><div class="big">Leaky TRAP excluded · verified live · OK — 0 findings</div>'
        '<div class="small">Official test split: 16 icy episodes · 1,181 rows · 60 warning positives · MuJoCo Ant-v5 simulation</div></div>'
        + demo_video.pill("✓ VERIFIED LIVE", "green")
        + "</div>"
        + demo_video.closing_block(
            "Door 17 — Give Tabby Limbs · one guarded live run · 3 fits · 254 predicts · 341.3 s · "
            "29 tests in test_door17.py + demo-video tests"
        )
    )
    s7 = demo_video.scene_section(
        7,
        total,
        right="Door 17 / 08 · Takeaway",
        heading="Takeaway · few-shot adaptation with a guardrail",
        subheading="Live TabPFN-4 · verified_live: true · official test split · all code, data and charts in the public repo",
        body_html=closing_body,
        pill_html=demo_video.pill("● LIVE TABPFN-4"),
        footer_center=_footer_center("DOOR 17 · GIVE TABBY LIMBS"),
        live_text=FOOTER_LIVE,
    )

    return demo_video.deck_html("Door 17 — Give Tabby Limbs", [s1, s2, s3, s4, s5, s6, s7], css_extra=DECK_CSS)


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------


def record_video(
    *,
    out_path: Path,
    metrics_path: Path,
    timing_path: Path,
    cache_meta_path: Path,
    script_path: Path,
    chart1_path: Path,
    chart2_path: Path,
    gif_path: Path,
    voice: str,
    speed: float,
    work_dir: Path,
    model_dir: Optional[Path] = None,
    hex_check: bool = True,
) -> Dict[str, Any]:
    load_live_metrics(metrics_path)
    load_live_timing(timing_path, cache_meta_path)
    rows = demo_video.parse_script_scenes(script_path)
    if len(rows) != EXPECTED_SCENES:
        raise RuntimeError(
            "VIDEO_SCRIPT.md scene plan has %d narrated scenes, expected %d." % (len(rows), EXPECTED_SCENES)
        )
    scenes: List[str] = [row["narration"] for row in rows]
    html_text = build_deck_html(chart1_path, chart2_path, gif_path)
    return demo_video.record_demo(
        out_path=out_path,
        work_dir=work_dir,
        deck_html=html_text,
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
    parser.add_argument("--cache-meta", default=str(DEFAULT_CACHE_META), help="Live cache metadata path.")
    parser.add_argument("--script", default=str(DEFAULT_SCRIPT), help="VIDEO_SCRIPT.md path.")
    parser.add_argument("--chart1", default=str(DEFAULT_CHART_1), help="Chart 1 PNG (sim_surface_adaptation.png).")
    parser.add_argument("--chart2", default=str(DEFAULT_CHART_2), help="Chart 2 PNG (fall_warning_calibration.png).")
    parser.add_argument("--gif", default=str(DEFAULT_GIF), help="Control-loop GIF (tabby_quadruped_control.gif).")


def main(argv: Optional[Sequence[str]] = None) -> int:
    return demo_video.run_video_cli(
        door_label="Door 17",
        description="Record the Door 17 demo video from committed live metrics, timing and KC Terminal charts.",
        default_out=DEFAULT_OUT,
        scene_labels=SCENE_LABELS,
        record_fn=record_video,
        door_arguments=_add_door_arguments,
        door_kwargs=lambda args: {
            "metrics_path": Path(args.metrics),
            "timing_path": Path(args.timing),
            "cache_meta_path": Path(args.cache_meta),
            "script_path": Path(args.script),
            "chart1_path": Path(args.chart1),
            "chart2_path": Path(args.chart2),
            "gif_path": Path(args.gif),
        },
        argv=argv,
    )


if __name__ == "__main__":
    sys.exit(main())
