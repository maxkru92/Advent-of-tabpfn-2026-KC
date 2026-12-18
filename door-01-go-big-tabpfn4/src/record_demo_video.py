#!/usr/bin/env python3
"""Record the Door 01 demo video from committed artifacts.

Rebuilds ``results/demo_video.mp4`` from ``VIDEO_SCRIPT.md`` without API calls
or TabPFN-4 credentials (the shared Kokoro model files download once if missing):

1. validates ``results/metrics.json`` (live TabPFN-4 run + script headline numbers),
2. builds the six-scene 1920x1080 deck with the committed KC Terminal charts,
3. screenshots each scene with Playwright (Chrome/Chromium, headless),
4. synthesizes the voice-over with the local neural Kokoro-82M voice
   (``kokoro-onnx``, voice ``af_heart``, speed 1.1 by default; natural pace),
5. assembles the synchronized 48 kHz voice track and encodes H.264/AAC with ffmpeg.

Requirements: ``kokoro-onnx`` (``pip install kokoro-onnx``), ``ffmpeg`` +
``ffprobe`` on PATH, Playwright with Chrome or Chromium installed, and
``results/metrics.json``, ``results/scaling_auc_vs_rows.png``,
``results/tail_calibration_reliability.png``. The Kokoro model files
(``kokoro-v1.0.onnx`` + ``voices-v1.0.bin``, about 350 MB) are downloaded once
to ``~/.cache/kokoro-onnx`` (or ``--model-dir`` / ``$KOKORO_CACHE_DIR``) when
missing; no API calls and no credentials are needed.

Usage (from the repository root)::

    .venv/bin/python door-01-go-big-tabpfn4/src/record_demo_video.py
    .venv/bin/python door-01-go-big-tabpfn4/src/record_demo_video.py \
        --work-dir door-01-go-big-tabpfn4/data/video_work

The optional work directory keeps ``deck.html``, ``scene1.png``..``scene6.png``,
``scene1.wav``..``scene6.wav``, ``voice_track.wav`` and ``timeline.json`` for
inspection; otherwise a temporary directory is used and removed. The output MP4
is written to a temporary sibling and replaces the target only after a
successful encode and ffprobe check.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared import demo_video, tts_voice  # noqa: E402

DEFAULT_OUT = DOOR_DIR / "results" / "demo_video.mp4"
DEFAULT_METRICS = DOOR_DIR / "results" / "metrics.json"
DEFAULT_CHART_1 = DOOR_DIR / "results" / "scaling_auc_vs_rows.png"
DEFAULT_CHART_2 = DOOR_DIR / "results" / "tail_calibration_reliability.png"

DEFAULT_VOICE = tts_voice.DEFAULT_VOICE
DEFAULT_SPEED = tts_voice.DEFAULT_SPEED
KOKORO_SAMPLE_RATE = tts_voice.KOKORO_SAMPLE_RATE
KOKORO_SENTENCE_PAUSE = tts_voice.SENTENCE_PAUSE
KOKORO_CLAUSE_PAUSE = tts_voice.CLAUSE_PAUSE
KOKORO_MODEL_NAME = tts_voice.KOKORO_MODEL_NAME
KOKORO_VOICES_NAME = tts_voice.KOKORO_VOICES_NAME
ensure_kokoro_model = tts_voice.ensure_model
LEAD_IN = demo_video.LEAD_IN
PRE_VOICE = demo_video.PRE_VOICE
POST_VOICE = demo_video.POST_VOICE
SAMPLE_RATE = demo_video.SAMPLE_RATE
MAX_DURATION_SECONDS = demo_video.MAX_DURATION_SECONDS
VIDEO_WIDTH = demo_video.VIDEO_WIDTH
VIDEO_HEIGHT = demo_video.VIDEO_HEIGHT
VIDEO_FPS = demo_video.VIDEO_FPS
# Terms that the optional `hex transcribe` check should hear in the final video.
HEX_EXPECTED_TERMS = ("PR AUC", "ROC AUC", "HIST GB", "reessency")

SCENES: List[str] = [
    "Can TabPFN-4 scale to seventy-five thousand noisy intraday rows without leaking the future? And what breaks when we shrink the context to ten thousand rows?",
    "Door 01 has 107,969 ES intraday states with twenty point-in-time features. We drop the final train session — 390 rows — before validation, leaving 74,579 eligible train rows and a clean 16,800-row test split across 44 sessions.",
    "We grow the in-context window from two thousand to all 74,579 eligible rows with live TabPFN-4, cached for reproducibility. On top we test exponential recency weights with half-life picked on validation, a thousand-replicate session-cluster bootstrap, a disjoint every-fifteenth-bar check, and selective prediction. The high-volatility stress slice is the top quartile of a train-only VIX, realized-vol and range composite — 5,608 test rows.",
    "The full-context live TabPFN-4 reaches PR-AUC 0.501, Brier 0.2501, Brier Skill Score plus 0.0000 and ECE 0.024, up from PR-AUC 0.496, Brier 0.2544, BSS minus 0.017 and ECE 0.058 at the classic 10k subsample. ROC-AUC rises from 0.506 to 0.529 and beats HistGradientBoosting at 0.504 and Logistic Regression at 0.505. The paired session bootstrap shows the Brier and BSS gains over 10k have confidence intervals excluding zero, while the PR-AUC delta interval is wide.",
    "In the high-volatility tail, full context improves ECE from 0.094 to 0.046 and Brier from 0.257 to 0.253, but the ranking gain is modest — PR-AUC 0.471 to 0.475 — and HistGB actually ranks that slice higher at 0.497 PR-AUC with worse calibration. The validation-selected 90-session recency arm gives ECE 0.0425 but its test deltas versus unweighted full are null within confidence intervals. Selective prediction is also not a free lunch: accuracy goes from 52.1 percent to 53.0 percent at 54 percent coverage, then flattens.",
    "Our decision rule: serve the full embargoed context, keep recency weighting out under the Brier gate, skip the confidence filter, and make no trading claim. Code, live metrics, cached predictions and charts are in the public repo.",
]


# ---------------------------------------------------------------------------
# Live metrics validation
# ---------------------------------------------------------------------------


def _close(actual: Any, expected: float, tol: float, label: str) -> None:
    if actual is None or not math.isfinite(float(actual)) or abs(float(actual) - expected) > tol:
        raise RuntimeError(
            "metrics.json no longer matches the recorded video script at %s: got %r, expected %.6g +/- %.1g. "
            "Update the narration, deck and VIDEO_SCRIPT.md before re-recording."
            % (label, actual, expected, tol)
        )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def verify_metrics(payload: Dict[str, Any]) -> None:
    """Fail closed if the committed live metrics drift from the video script."""
    meta = payload.get("meta") or {}
    _require(meta.get("execution_mode") == "live", "Video script requires live metrics.json (execution_mode=live).")
    _require(meta.get("live_tabpfn_used") is True, "Video script requires live_tabpfn_used=true.")
    _require(meta.get("offline_surrogate") is False, "Refusing to record from the offline-demo surrogate.")
    _require(meta.get("tabpfn_arm_id") == "tabpfn4_live", "Expected tabpfn4_live arm in metrics.json.")
    _require(meta.get("dataset") == "shared/datasets/door01_go_big.parquet", "Unexpected dataset path in metrics.json.")
    _require(meta.get("split_rows") == {"train": 74969, "validation": 16200, "test": 16800}, "Split counts changed.")
    _require(meta.get("feature_count") == 20, "Feature count changed.")

    embargo = payload.get("embargo") or {}
    _require(embargo.get("train_rows_total") == 74969, "Embargo total train rows changed.")
    _require(embargo.get("train_rows_dropped") == 390, "Embargo dropped rows changed.")
    _require(embargo.get("train_rows_eligible") == 74579, "Eligible train rows changed.")
    _require(embargo.get("last_train_session") == "2026-08-06", "Last train session changed.")

    live_api = payload.get("live_api") or {}
    calls = live_api.get("calls") or {}
    _require(live_api.get("model_path") == "v4_default", "Live model_path changed.")
    _require(len(calls) == 11, "Expected 11 live API calls in metrics.json.")
    _require(live_api.get("estimated_credits_total_for_artifacts") == 207033, "Estimated credits changed.")
    _require(live_api.get("credit_cap") == 250000, "Credit cap changed.")

    proxy = payload.get("regime_proxy") or {}
    _require(proxy.get("test_high_vol_rows") == 5608, "High-vol test rows changed.")
    _close(proxy.get("score_threshold"), 1.396387, 5e-4, "regime_proxy.score_threshold")

    results = {row["context"]["label"]: row for row in payload.get("results") or []}
    _require(set(results) >= {"10k", "full"}, "metrics.json is missing 10k/full context rows.")
    _require(results["full"]["context"]["actual_rows"] == 74579, "Full context rows changed.")
    _require(results["10k"]["context"]["actual_rows"] == 10000, "10k context rows changed.")

    arm = "tabpfn4_live"
    for label, field, expected, tol in (
        ("full.pr_auc", results["full"]["metrics"][arm]["pr_auc"], 0.501287, 5e-5),
        ("full.brier", results["full"]["metrics"][arm]["brier"], 0.250069, 5e-5),
        ("full.bss", results["full"]["metrics"][arm]["bss"], 0.000016, 5e-7),
        ("full.ece", results["full"]["metrics"][arm]["ece"], 0.024197, 5e-5),
        ("full.roc_auc", results["full"]["metrics"][arm]["roc_auc"], 0.529406, 5e-5),
        ("10k.pr_auc", results["10k"]["metrics"][arm]["pr_auc"], 0.496050, 5e-5),
        ("10k.brier", results["10k"]["metrics"][arm]["brier"], 0.254415, 5e-5),
        ("10k.bss", results["10k"]["metrics"][arm]["bss"], -0.017298, 5e-5),
        ("10k.ece", results["10k"]["metrics"][arm]["ece"], 0.058489, 5e-5),
        ("10k.roc_auc", results["10k"]["metrics"][arm]["roc_auc"], 0.506038, 5e-5),
        ("full_histgb.roc_auc", results["full"]["metrics"]["hist_gradient_boosting"]["roc_auc"], 0.504475, 5e-5),
        ("full_logreg.roc_auc", results["full"]["metrics"]["logistic_regression"]["roc_auc"], 0.505325, 5e-5),
    ):
        _close(field, expected, tol, label)

    hv_full = results["full"]["regime_metrics"][arm]["high_volatility_stress"]
    hv_10k = results["10k"]["regime_metrics"][arm]["high_volatility_stress"]
    for label, field, expected, tol in (
        ("hv_full.pr_auc", hv_full["pr_auc"], 0.475494, 5e-5),
        ("hv_full.brier", hv_full["brier"], 0.252527, 5e-5),
        ("hv_full.ece", hv_full["ece"], 0.046386, 5e-5),
        ("hv_10k.pr_auc", hv_10k["pr_auc"], 0.470672, 5e-5),
        ("hv_10k.brier", hv_10k["brier"], 0.257271, 5e-5),
        ("hv_10k.ece", hv_10k["ece"], 0.094483, 5e-5),
    ):
        _close(field, expected, tol, label)

    hv_histgb = results["full"]["regime_metrics"]["hist_gradient_boosting"]["high_volatility_stress"]
    _close(hv_histgb["pr_auc"], 0.496695, 5e-5, "hv_histgb.pr_auc")
    _close(hv_histgb["ece"], 0.066157, 5e-5, "hv_histgb.ece")

    boot = payload.get("session_cluster_bootstrap") or {}
    _require(boot.get("n_replicates") == 1000, "Bootstrap replicates changed.")
    _require(boot.get("n_sessions") == 44, "Bootstrap session count changed.")
    deltas = boot.get("deltas") or {}
    full_minus_10k = deltas.get("full_minus_10k") or {}
    _require(full_minus_10k["brier"]["ci_high"] < 0, "Brier full-vs-10k CI no longer excludes 0.")
    _require(full_minus_10k["bss"]["ci_low"] > 0, "BSS full-vs-10k CI no longer excludes 0.")
    _require(
        full_minus_10k["pr_auc"]["ci_low"] < 0 < full_minus_10k["pr_auc"]["ci_high"],
        "PR-AUC full-vs-10k CI is no longer wide (includes 0).",
    )
    rec_delta = deltas.get("recency_minus_full") or {}
    for metric in ("pr_auc", "brier", "bss"):
        _require(
            rec_delta[metric]["ci_low"] < 0 < rec_delta[metric]["ci_high"],
            "Recency-vs-full %s CI no longer includes 0." % metric,
        )

    recency = payload.get("recency_weighting") or {}
    _require(recency.get("selected_half_life_sessions") == 90.0, "Recency half-life changed.")
    _close(
        recency["regime_metrics"]["high_volatility_stress"]["ece"],
        0.042506,
        5e-5,
        "recency.hv_ece",
    )

    disjoint = payload.get("disjoint_step15") or {}
    _require(disjoint.get("n_rows") == 1120 and disjoint.get("n_sessions") == 44, "Step-15 check changed.")

    selective = payload.get("selective_prediction") or {}
    curves = selective.get("curves", {}).get("full", {}).get(arm, [])
    _require(len(curves) >= 2, "Selective prediction curves are missing.")
    _close(curves[0]["directional_accuracy"], 0.521310, 5e-5, "selective.tau0_accuracy")
    _close(curves[1]["coverage"], 0.542857, 5e-5, "selective.tau002_coverage")
    _close(curves[1]["directional_accuracy"], 0.529934, 5e-5, "selective.tau002_accuracy")


def load_live_metrics(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError("Missing %s — run the live benchmark first." % path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError("Invalid metrics JSON at %s: %s" % (path, exc)) from exc
    if not isinstance(payload, dict):
        raise RuntimeError("metrics.json must contain a JSON object.")
    try:
        verify_metrics(payload)
    except (KeyError, TypeError, IndexError) as exc:
        raise RuntimeError(
            "metrics.json is missing or has malformed fields (%s: %s)." % (type(exc).__name__, exc)
        ) from exc
    return payload


# ---------------------------------------------------------------------------
# Voice-over + timeline
# ---------------------------------------------------------------------------


def probe_duration(path: Path) -> float:
    return demo_video.probe_duration(path)


def assemble_voice_track(
    clip_paths: Sequence[Path],
    *,
    lead_in: float = LEAD_IN,
    pre_voice: float = PRE_VOICE,
    post_voice: float = POST_VOICE,
    max_duration: float = MAX_DURATION_SECONDS,
) -> Tuple[Dict[str, Any], bytes]:
    """Build the PCM timeline from the six Door 01 scene clips (shared helper)."""
    return demo_video.assemble_voice_track(
        clip_paths,
        expected_scenes=len(SCENES),
        lead_in=lead_in,
        pre_voice=pre_voice,
        post_voice=post_voice,
        max_duration=max_duration,
        default_speed=DEFAULT_SPEED,
        probe=probe_duration,
    )


def write_wav_mono48k(path: Path, pcm: bytes) -> None:
    demo_video.write_wav_mono48k(path, pcm)


def preflight_environment(voice: str) -> None:
    """Check all external tools before writing frames or touching the output."""
    tts_voice.preflight_environment(voice)


def synthesize_voice_clips(
    scenes: Sequence[str],
    work_dir: Path,
    voice: str,
    speed: float,
    model_dir: Optional[Path] = None,
) -> List[Path]:
    """Synthesize one 48 kHz mono WAV per scene with the shared Kokoro voice."""
    return tts_voice.synthesize_scene_clips(scenes, work_dir, voice, speed, model_dir=model_dir)


# ---------------------------------------------------------------------------
# Deck HTML + Playwright screenshots
# ---------------------------------------------------------------------------

DECK_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Door 01 — Go Big with TabPFN-4</title>
<style>
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; background: #060c11; }
  .scene {
    position: relative; width: 1920px; height: 1080px; overflow: hidden;
    background:
      radial-gradient(circle at 12% -8%, rgba(0,229,255,.11), transparent 42%),
      radial-gradient(circle at 96% 108%, rgba(0,255,187,.07), transparent 40%),
      #060c11;
    color: #c8d6dc; font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    padding: 30px 56px 24px 56px; display: none;
  }
  .scene.active { display: block; }
  .grid {
    position: absolute; inset: 0; pointer-events: none; opacity: .20;
    background-image:
      linear-gradient(rgba(22,36,46,.75) 1px, transparent 1px),
      linear-gradient(90deg, rgba(22,36,46,.75) 1px, transparent 1px);
    background-size: 60px 60px;
  }
  .topbar {
    position: relative; z-index: 2; height: 36px; display: flex; align-items: center;
    justify-content: space-between; border-bottom: 1px solid #16242e;
    font-family: "SF Mono", Menlo, Monaco, Consolas, monospace; font-size: 15px;
    letter-spacing: .16em; text-transform: uppercase; color: #7d98a6; padding-bottom: 8px;
  }
  .topbar .brand { color: #00e5ff; font-weight: 700; }
  .topbar .right { color: #8fa7b4; }
  .footer {
    position: absolute; z-index: 3; left: 56px; right: 56px; bottom: 20px;
    display: flex; align-items: center; justify-content: space-between;
    border-top: 1px solid #16242e; padding-top: 10px;
    font-family: "SF Mono", Menlo, Monaco, Consolas, monospace; font-size: 14px;
    letter-spacing: .10em; text-transform: uppercase; color: #5a7280;
  }
  .footer .live { color: #00ffbb; font-weight: 700; letter-spacing: .12em; }
  .footer .dot { color: #00e5ff; }
  .footer .progress { display: flex; gap: 6px; align-items: center; }
  .footer .bar { width: 34px; height: 4px; background: #16242e; }
  .footer .bar.on { background: #00e5ff; }
  .pill {
    display: inline-flex; align-items: center; gap: 10px; padding: 8px 16px;
    border: 1px solid rgba(0,229,255,.45); background: rgba(0,229,255,.08);
    color: #00e5ff; border-radius: 3px; font-family: "SF Mono", Menlo, Monaco, Consolas, monospace;
    font-size: 17px; font-weight: 700; letter-spacing: .14em; text-transform: uppercase;
  }
  .pill.green { border-color: rgba(0,255,187,.45); background: rgba(0,255,187,.08); color: #00ffbb; }
  .pill.red { border-color: rgba(255,0,85,.45); background: rgba(255,0,85,.08); color: #ff5c8a; }
  .pill.gold { border-color: rgba(212,175,55,.55); background: rgba(212,175,55,.08); color: #d4af37; }
  .card {
    background: rgba(10,18,24,.88); border: 1px solid #16242e; border-radius: 6px;
    box-shadow: 0 0 0 1px rgba(0,229,255,.03) inset;
  }
  .mono { font-family: "SF Mono", Menlo, Monaco, Consolas, monospace; }
  .muted { color: #7d98a6; }
  .cyan { color: #00e5ff; }
  .green { color: #00ffbb; }
  .red { color: #ff5c8a; }
  .gold { color: #d4af37; }
  .violet { color: #a78bfa; }

  /* Scene 1 */
  .hero { position: relative; z-index: 2; display: grid; grid-template-columns: 1.25fr .75fr; gap: 52px; margin-top: 80px; align-items: start; }
  .hero-kicker { display: flex; gap: 14px; align-items: center; margin-bottom: 28px; }
  .hero h1 { margin: 0; font-size: 104px; line-height: .96; letter-spacing: -0.045em; color: #eef8fb; font-weight: 800; }
  .hero h1 .accent { color: #00e5ff; }
  .hero .subtitle { margin-top: 26px; font-size: 31px; line-height: 1.3; color: #a9bfca; max-width: 1080px; }
  .hero .subtitle strong { color: #eef8fb; }
  .hero-stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-top: 46px; max-width: 1110px; }
  .stat { padding: 20px 22px; border-top: 2px solid #00e5ff; background: rgba(10,18,24,.85); border-right: 1px solid #16242e; border-bottom: 1px solid #16242e; border-left: 1px solid #16242e; border-radius: 0 0 5px 5px; }
  .stat .value { font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 36px; font-weight: 700; color: #eef8fb; letter-spacing: -0.03em; }
  .stat .label { margin-top: 8px; font-size: 16px; color: #7d98a6; text-transform: uppercase; letter-spacing: .08em; }
  .ladder { padding: 26px 28px 24px; }
  .ladder .head { font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 15px; letter-spacing: .14em; color: #7d98a6; text-transform: uppercase; border-bottom: 1px solid #16242e; padding-bottom: 14px; margin-bottom: 18px; }
  .ladder-row { display: grid; grid-template-columns: 84px 1fr 88px; align-items: center; gap: 14px; font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 19px; margin: 15px 0; color: #b7cbd4; }
  .ladder-row .track { height: 12px; background: #0e1820; border: 1px solid #16242e; position: relative; }
  .ladder-row .fill { height: 100%; background: linear-gradient(90deg, #007c99, #00e5ff); }
  .ladder-row.classic .fill { background: linear-gradient(90deg, #8f6d13, #d4af37); }
  .ladder-row.full .fill { background: linear-gradient(90deg, #008866, #00ffbb); }
  .ladder-row.classic { color: #d4af37; }
  .ladder-row.full { color: #00ffbb; }
  .ladder-foot { margin-top: 20px; padding-top: 15px; border-top: 1px solid #16242e; font-size: 17px; line-height: 1.45; color: #7d98a6; }

  /* Shared scene titles */
  .scene-title { position: relative; z-index: 2; margin-top: 18px; display: flex; align-items: flex-end; justify-content: space-between; gap: 24px; }
  .scene-title h2 { margin: 0; font-size: 44px; letter-spacing: -0.03em; color: #eef8fb; font-weight: 750; }
  .scene-title .sub { margin-top: 8px; font-size: 20px; color: #8fa7b4; }
  .scene-content { position: relative; z-index: 2; }

  /* Scene 2 */
  .metric-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-top: 30px; }
  .metric-card { padding: 20px 24px; border-left: 2px solid #00e5ff; }
  .metric-card .num { font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 42px; font-weight: 700; color: #eef8fb; letter-spacing: -0.04em; line-height: 1.05; }
  .metric-card .cap { margin-top: 8px; font-size: 17px; color: #8fa7b4; line-height: 1.3; }
  .timeline { margin-top: 28px; padding: 26px 28px 24px; }
  .timeline-label { font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 15px; letter-spacing: .14em; text-transform: uppercase; color: #7d98a6; margin-bottom: 18px; }
  .flow { display: flex; align-items: stretch; gap: 14px; }
  .flow-box { flex: 1; padding: 20px 20px; background: #0a1218; border: 1px solid #16242e; border-radius: 5px; }
  .flow-box .tag { font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 14px; letter-spacing: .12em; text-transform: uppercase; color: #7d98a6; }
  .flow-box .big { margin-top: 9px; font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 34px; font-weight: 700; color: #eef8fb; }
  .flow-box .small { margin-top: 7px; font-size: 17px; line-height: 1.35; color: #8fa7b4; }
  .flow-box.train { border-top: 3px solid #00e5ff; }
  .flow-box.embargo { border-top: 3px solid #d4af37; background: rgba(212,175,55,.05); }
  .flow-box.embargo .big { color: #d4af37; }
  .flow-box.eligible { border-top: 3px solid #00ffbb; background: rgba(0,255,187,.04); }
  .flow-box.eligible .big { color: #00ffbb; }
  .flow-box.valid { border-top: 3px solid #8b5cf6; }
  .flow-box.test { border-top: 3px solid #00e5ff; }
  .arrow { align-self: center; color: #5a7280; font-size: 30px; font-family: monospace; }
  .embargo-note { margin-top: 20px; padding: 16px 20px; border-left: 3px solid #d4af37; background: rgba(212,175,55,.06); font-size: 20px; line-height: 1.4; color: #c8d6dc; }
  .embargo-note strong { color: #d4af37; }
  .dataset-foot { margin-top: 18px; display: flex; justify-content: space-between; font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 16px; color: #7d98a6; letter-spacing: .04em; }

  /* Scene 3 */
  .method-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px; margin-top: 24px; }
  .method-card { padding: 22px 24px 20px; min-height: 236px; border-top: 2px solid #00e5ff; }
  .method-card .idx { font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 14px; letter-spacing: .14em; color: #00e5ff; text-transform: uppercase; }
  .method-card h3 { margin: 10px 0 10px; font-size: 26px; line-height: 1.15; color: #eef8fb; letter-spacing: -0.015em; }
  .method-card p { margin: 0; font-size: 18px; line-height: 1.42; color: #9db4c0; }
  .method-card strong { color: #eef8fb; font-weight: 650; }
  .method-card.gold { border-top-color: #d4af37; } .method-card.gold .idx { color: #d4af37; }
  .method-card.green { border-top-color: #00ffbb; } .method-card.green .idx { color: #00ffbb; }
  .method-card.violet { border-top-color: #8b5cf6; } .method-card.violet .idx { color: #a78bfa; }
  .method-foot { margin-top: 18px; padding: 15px 20px; display: flex; justify-content: space-between; gap: 14px; font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 15px; color: #8fa7b4; border: 1px solid #16242e; background: rgba(10,18,24,.8); }
  .method-foot .hi { color: #00ffbb; }

  /* Chart scenes */
  .chart-grid { display: grid; grid-template-columns: 1400px 1fr; gap: 24px; margin-top: 12px; align-items: start; }
  .chart-img { display: block; width: 1400px; height: 820px; border: 1px solid #16242e; border-radius: 4px; }
  .side { height: 820px; display: flex; flex-direction: column; gap: 14px; }
  .side-card { padding: 18px 20px 16px; border-left: 3px solid #00e5ff; }
  .side-card.gold { border-left-color: #d4af37; }
  .side-card.green { border-left-color: #00ffbb; }
  .side-card.red { border-left-color: #ff5c8a; }
  .side-card .label { font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 13px; letter-spacing: .13em; text-transform: uppercase; color: #7d98a6; margin-bottom: 10px; }
  .side-card .main-metric { display: flex; align-items: baseline; justify-content: space-between; gap: 12px; margin: 6px 0; }
  .side-card .main-metric .mname { font-size: 18px; color: #9db4c0; }
  .side-card .main-metric .mval { font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 27px; font-weight: 700; color: #eef8fb; }
  .side-card .delta { font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 14px; line-height: 1.35; color: #7d98a6; margin-top: 5px; }
  .side-card .delta .pos { color: #00ffbb; } .side-card .delta .neg { color: #ff5c8a; }
  .side-card .row { display: flex; justify-content: space-between; align-items: baseline; font-size: 18px; margin: 8px 0; color: #a9bfca; }
  .side-card .row b { font-family: "SF Mono", Menlo, Consolas, monospace; color: #eef8fb; font-size: 22px; }
  .side-card ul { margin: 0; padding-left: 18px; }
  .side-card li { font-size: 18px; line-height: 1.38; color: #a9bfca; margin: 6px 0; }
  .side-card li b { color: #eef8fb; }
  .side-card .tiny { margin-top: 8px; font-size: 15px; line-height: 1.35; color: #7d98a6; }
  .chart-caption { font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 15px; letter-spacing: .05em; color: #7d98a6; margin-top: 0; }

  /* Scene 6 */
  .decision-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-top: 28px; }
  .decision-card { padding: 26px 30px; min-height: 196px; border-left: 4px solid #00e5ff; }
  .decision-card .tag { font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 16px; letter-spacing: .16em; text-transform: uppercase; color: #00e5ff; font-weight: 700; }
  .decision-card h3 { margin: 13px 0 9px; font-size: 32px; color: #eef8fb; letter-spacing: -0.02em; }
  .decision-card p { margin: 0; font-size: 20px; line-height: 1.42; color: #9db4c0; }
  .decision-card.gold { border-left-color: #d4af37; } .decision-card.gold .tag { color: #d4af37; }
  .decision-card.red { border-left-color: #ff5c8a; } .decision-card.red .tag { color: #ff5c8a; }
  .decision-card.green { border-left-color: #00ffbb; } .decision-card.green .tag { color: #00ffbb; }
  .closing { margin-top: 24px; padding: 22px 26px; display: flex; justify-content: space-between; align-items: center; gap: 24px; }
  .closing .url { font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 28px; color: #eef8fb; letter-spacing: -0.02em; }
  .closing .meta { margin-top: 8px; font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 16px; color: #7d98a6; }
</style>
</head>
<body>

<!-- Scene 1 -->
<section class="scene" id="s1">
  <div class="grid"></div>
  <div class="topbar"><span><span class="brand">KRUPP CAPITAL</span> · ADVENT OF TABPFN-4 2026</span><span class="right">Door 01 / 08 · Deadline 2026-12-22</span></div>
  <div class="hero">
    <div>
      <div class="hero-kicker"><span class="pill">● LIVE TABPFN-4</span><span class="pill gold">FLAGSHIP SCALING BENCHMARK</span></div>
      <h1>Door 01 —<br><span class="accent">Go Big</span> with TabPFN-4</h1>
      <div class="subtitle">Can TabPFN-4 scale to <strong>75,000 noisy intraday rows</strong> without leaking the future? And what breaks when we shrink the context to <strong>10,000 rows</strong>?</div>
      <div class="hero-stats">
        <div class="stat"><div class="value">107,969</div><div class="label">ES RTH bars</div></div>
        <div class="stat"><div class="value">20</div><div class="label">Point-in-time features</div></div>
        <div class="stat"><div class="value">16,800</div><div class="label">Official test rows</div></div>
        <div class="stat"><div class="value">44</div><div class="label">Test sessions</div></div>
      </div>
    </div>
    <div class="card ladder">
      <div class="head">Context escalation · TabPFN-4 live API</div>
      <div class="ladder-row"><span>2k</span><div class="track"><div class="fill" style="width:4%"></div></div><span>2,000</span></div>
      <div class="ladder-row"><span>5k</span><div class="track"><div class="fill" style="width:9%"></div></div><span>5,000</span></div>
      <div class="ladder-row classic"><span>10k</span><div class="track"><div class="fill" style="width:18%"></div></div><span>10,000</span></div>
      <div class="ladder-row"><span>25k</span><div class="track"><div class="fill" style="width:36%"></div></div><span>25,000</span></div>
      <div class="ladder-row"><span>50k</span><div class="track"><div class="fill" style="width:68%"></div></div><span>50,000</span></div>
      <div class="ladder-row full"><span>full</span><div class="track"><div class="fill" style="width:100%"></div></div><span>74,579</span></div>
      <div class="ladder-foot"><span class="gold">10k</span> is the classic subsample. <span class="green">Full</span> is the embargoed eligible train context.<br>Live run: <b>11 API calls · 207,033 estimated credits</b>.</div>
    </div>
  </div>
  <div class="footer"><span><span class="live">● LIVE TABPFN-4</span> · live_tabpfn_used: true · model_path="v4_default"</span><span class="mono">OFFICIAL TEST SPLIT · 16,800 ROWS</span><span class="progress"><span>01 / 06</span><span class="bar on"></span><span class="bar"></span><span class="bar"></span><span class="bar"></span><span class="bar"></span><span class="bar"></span></span></div>
</section>

<!-- Scene 2 -->
<section class="scene" id="s2">
  <div class="grid"></div>
  <div class="topbar"><span><span class="brand">KRUPP CAPITAL</span> · ADVENT OF TABPFN-4 2026</span><span class="right">Door 01 / 08 · Dataset &amp; embargo</span></div>
  <div class="scene-title"><div><h2>Dataset &amp; embargo</h2><div class="sub">door01_go_big.parquet · 107,969 ES RTH bars · official chronological split</div></div><span class="pill">● LIVE TABPFN-4</span></div>
  <div class="scene-content">
    <div class="metric-row">
      <div class="metric-card card"><div class="num">107,969</div><div class="cap">ES RTH bars with a valid forward label</div></div>
      <div class="metric-card card"><div class="num">20</div><div class="cap">Point-in-time features, no look-ahead</div></div>
      <div class="metric-card card"><div class="num">74,579</div><div class="cap">Eligible train rows after embargo</div></div>
      <div class="metric-card card"><div class="num">16,800</div><div class="cap">Official test rows · 44 NY sessions</div></div>
    </div>
    <div class="timeline card">
      <div class="timeline-label">Chronological split · time flows left to right</div>
      <div class="flow">
        <div class="flow-box train"><div class="tag">Train · official</div><div class="big">74,969</div><div class="small">rows before embargo</div></div>
        <div class="arrow">→</div>
        <div class="flow-box embargo"><div class="tag">Embargo</div><div class="big">−390</div><div class="small">final train session 2026-08-06 + 15-bar boundary rule</div></div>
        <div class="arrow">→</div>
        <div class="flow-box eligible"><div class="tag">Eligible train</div><div class="big">74,579</div><div class="small">chronological context · no shuffle</div></div>
        <div class="arrow">→</div>
        <div class="flow-box valid"><div class="tag">Validation</div><div class="big">16,200</div><div class="small">untouched by threshold tuning</div></div>
        <div class="arrow">→</div>
        <div class="flow-box test"><div class="tag">Test · evaluated once</div><div class="big">16,800</div><div class="small">44 NY sessions · 15-bar label horizon</div></div>
      </div>
      <div class="embargo-note"><strong>Embargo:</strong> drop the last train session (390 rows) and any train row within 15 minutes (= 15 bars) before the first validation timestamp → <strong>74,579 eligible train rows</strong>; test evaluated once on the official split.</div>
    </div>
    <div class="dataset-foot"><span>2025-11-03 → 2026-12-04 (UTC) · target: ES close 15 bars ahead &gt; current close</span><span>official test split · 16,800 rows</span></div>
  </div>
  <div class="footer"><span><span class="live">● LIVE TABPFN-4</span> · live_tabpfn_used: true · model_path="v4_default"</span><span class="mono">OFFICIAL TEST SPLIT · 16,800 ROWS</span><span class="progress"><span>02 / 06</span><span class="bar on"></span><span class="bar on"></span><span class="bar"></span><span class="bar"></span><span class="bar"></span><span class="bar"></span></span></div>
</section>

<!-- Scene 3 -->
<section class="scene" id="s3">
  <div class="grid"></div>
  <div class="topbar"><span><span class="brand">KRUPP CAPITAL</span> · ADVENT OF TABPFN-4 2026</span><span class="right">Door 01 / 08 · Method</span></div>
  <div class="scene-title"><div><h2>Method · live TabPFN-4 API</h2><div class="sub">model_path="v4_default" · 11 calls · 207,033 estimated credits (cap 250,000) · cached for reproducibility</div></div><span class="pill">● LIVE TABPFN-4</span></div>
  <div class="scene-content">
    <div class="method-grid">
      <div class="method-card card"><div class="idx">01 · Context scaling</div><h3>2k → full, six windows</h3><p>Contexts <strong>2k, 5k, 10k, 25k, 50k, full (74,579)</strong>. The k most recent eligible train rows in chronological order; no shuffle. Each fit tested once on all 16,800 test rows.</p></div>
      <div class="method-card card green"><div class="idx">02 · Live API budget</div><h3>Hosted TabPFN-4 only</h3><p>Genuine hosted API inference with <strong>11 calls and 207,033 estimated credits</strong> (cap 250,000). Probabilities and timing are cached; reruns make zero new API calls.</p></div>
      <div class="method-card card gold"><div class="idx">03 · Recency-weighted arm</div><h3>Half-life chosen on validation</h3><p>Exponential session-age decay <strong>0.5^(age/half_life)</strong> over the full 74,579-row context. Candidates <strong>10 / 30 / 90 sessions</strong>; lowest validation Brier selects <strong>90 sessions</strong>. Test never used for selection.</p></div>
      <div class="method-card card violet"><div class="idx">04 · Uncertainty</div><h3>Session-cluster bootstrap</h3><p><strong>1,000 replicates over the 44 NY test sessions</strong> with identical draws across models for paired deltas; percentile 95% CIs account for 14/15-bar label overlap.</p></div>
      <div class="method-card card"><div class="idx">05 · Robustness checks</div><h3>Disjoint step=15 &amp; selective prediction</h3><p>Disjoint <strong>step=15</strong> check on 1,120 test rows across 44 sessions. Selective prediction keeps |p − 0.5| ≥ tau; coverage, accuracy, Brier and ECE are reported.</p></div>
      <div class="method-card card green"><div class="idx">06 · Stress slice</div><h3>High-volatility tail</h3><p>Top quartile of a <strong>train-only</strong> standardized composite of VIX, 60m realized vol and range. Threshold <strong>1.396</strong> applied unchanged: <strong>5,608 of 16,800 test rows (33.4%)</strong>.</p></div>
    </div>
    <div class="method-foot"><span><span class="hi">● Live:</span> tabpfn_client · v4_default · live_tabpfn_used: true</span><span><span class="hi">● Split:</span> official train / validation / test · test evaluated once</span><span><span class="hi">● Calibration:</span> Brier, BSS, log loss, ECE</span></div>
  </div>
  <div class="footer"><span><span class="live">● LIVE TABPFN-4</span> · live_tabpfn_used: true · model_path="v4_default"</span><span class="mono">OFFICIAL TEST SPLIT · 16,800 ROWS</span><span class="progress"><span>03 / 06</span><span class="bar on"></span><span class="bar on"></span><span class="bar on"></span><span class="bar"></span><span class="bar"></span><span class="bar"></span></span></div>
</section>

<!-- Scene 4 -->
<section class="scene" id="s4">
  <div class="grid"></div>
  <div class="topbar"><span><span class="brand">KRUPP CAPITAL</span> · ADVENT OF TABPFN-4 2026</span><span class="right">Door 01 / 08 · Chart 1 — context scaling</span></div>
  <div class="scene-title"><div><h2>Chart 1 · Context scaling</h2><div class="sub">PR-AUC (left) &amp; BSS (right) vs context · official test split · live TabPFN-4 vs HistGB</div></div><span class="pill">● LIVE TABPFN-4</span></div>
  <div class="scene-content">
    <div class="chart-grid">
      <img class="chart-img" src="__CHART1__" alt="Door 01 context scaling live TabPFN-4 chart">
      <div class="side">
        <div class="side-card card">
          <div class="label">Full context · 74,579 rows · live</div>
          <div class="main-metric"><span class="mname">PR-AUC</span><span class="mval">0.5013</span></div>
          <div class="main-metric"><span class="mname">Brier</span><span class="mval">0.2501</span></div>
          <div class="main-metric"><span class="mname">BSS</span><span class="mval green">+0.0000</span></div>
          <div class="delta">raw BSS <b>+0.000016</b> · ECE <b>0.0242</b></div>
        </div>
        <div class="side-card gold card">
          <div class="label">10k classic → full · official test</div>
          <div class="row"><span>PR-AUC</span><b>0.496 → 0.501</b></div>
          <div class="delta">delta CI includes 0 (wide: −0.0287 … +0.0377)</div>
          <div class="row"><span>Brier</span><b>0.2544 → 0.2501</b></div>
          <div class="row"><span>BSS</span><b>−0.017 → <span class="green">+0.0000</span></b></div>
          <div class="delta">Brier &amp; BSS paired session-bootstrap CIs exclude 0</div>
          <div class="row"><span>ECE</span><b>0.058 → 0.024</b></div>
        </div>
        <div class="side-card green card">
          <div class="label">Baselines · full context · test</div>
          <div class="row"><span>TabPFN-4 ROC-AUC</span><b>0.529</b></div>
          <div class="row"><span>HistGradientBoosting ROC-AUC</span><b>0.504</b></div>
          <div class="row"><span>Logistic Regression ROC-AUC</span><b>0.505</b></div>
          <div class="delta">Ranking + calibration shown together: Brier / ECE above</div>
        </div>
      </div>
    </div>
  </div>
  <div class="footer"><span><span class="live">● LIVE TABPFN-4</span> · live_tabpfn_used: true · model_path="v4_default"</span><span class="mono">OFFICIAL TEST SPLIT · 16,800 ROWS · 44 SESSIONS</span><span class="progress"><span>04 / 06</span><span class="bar on"></span><span class="bar on"></span><span class="bar on"></span><span class="bar on"></span><span class="bar"></span><span class="bar"></span></span></div>
</section>

<!-- Scene 5 -->
<section class="scene" id="s5">
  <div class="grid"></div>
  <div class="topbar"><span><span class="brand">KRUPP CAPITAL</span> · ADVENT OF TABPFN-4 2026</span><span class="right">Door 01 / 08 · Chart 2 — tail calibration</span></div>
  <div class="scene-title"><div><h2>Chart 2 · Tail calibration</h2><div class="sub">High-volatility stress slice · top quartile train-only composite · 5,608 test rows · live TabPFN-4</div></div><span class="pill">● LIVE TABPFN-4</span></div>
  <div class="scene-content">
    <div class="chart-grid">
      <img class="chart-img" src="__CHART2__" alt="Door 01 tail calibration live TabPFN-4 chart">
      <div class="side">
        <div class="side-card card">
          <div class="label">High-volatility tail · full vs 10k</div>
          <div class="row"><span>ECE</span><b>0.094 → <span class="green">0.046</span></b></div>
          <div class="row"><span>Brier</span><b>0.257 → 0.253</b></div>
          <div class="row"><span>PR-AUC</span><b>0.471 → 0.475</b></div>
          <div class="delta">modest ranking gain; calibration improves sharply</div>
        </div>
        <div class="side-card red card">
          <div class="label">Baseline check · high-vol tail</div>
          <div class="row"><span>HistGB PR-AUC</span><b>0.4967</b></div>
          <div class="row"><span>TabPFN-4 PR-AUC</span><b>0.4755</b></div>
          <div class="delta">HistGB ranks the slice higher at 0.497 PR-AUC but with worse calibration (ECE 0.066 vs 0.046)</div>
        </div>
        <div class="side-card gold card">
          <div class="label">Honest caveats · official test</div>
          <ul>
            <li><b>Recency (90-session):</b> high-vol ECE 0.0425; test deltas vs unweighted full are null within CIs.</li>
            <li><b>Selective prediction:</b> accuracy 52.1% → 53.0% at 54% coverage, then flattens; no free lunch.</li>
            <li><b>Uncertainty:</b> 44 sessions; cluster-bootstrap intervals are wide.</li>
          </ul>
        </div>
      </div>
    </div>
  </div>
  <div class="footer"><span><span class="live">● LIVE TABPFN-4</span> · live_tabpfn_used: true · model_path="v4_default"</span><span class="mono">OFFICIAL TEST SPLIT · HIGH-VOL SLICE · 5,608 ROWS</span><span class="progress"><span>05 / 06</span><span class="bar on"></span><span class="bar on"></span><span class="bar on"></span><span class="bar on"></span><span class="bar on"></span><span class="bar"></span></span></div>
</section>

<!-- Scene 6 -->
<section class="scene" id="s6">
  <div class="grid"></div>
  <div class="topbar"><span><span class="brand">KRUPP CAPITAL</span> · ADVENT OF TABPFN-4 2026</span><span class="right">Door 01 / 08 · Decision rule</span></div>
  <div class="scene-title"><div><h2>Decision rule</h2><div class="sub">Serving rule from the official test evidence · live TabPFN-4 · 16,800 test rows</div></div><span class="pill">● LIVE TABPFN-4</span></div>
  <div class="scene-content">
    <div class="decision-grid">
      <div class="decision-card card"><div class="tag">Serve</div><h3>Unweighted full context</h3><p><strong>74,579 eligible train rows</strong> · full embargoed context. Best Brier, BSS, PR-AUC and log loss among the arms on the official test split; ROC-AUC 0.529.</p></div>
      <div class="decision-card card gold"><div class="tag">Reject</div><h3>Recency weighting</h3><p>Rejected under the Brier gate: validation-selected 90-session arm gives no test gain; deltas vs unweighted full are null within confidence intervals.</p></div>
      <div class="decision-card card red"><div class="tag">Skip</div><h3>Selective confidence filter</h3><p>Accuracy moves <strong>52.1% → 53.0% at 54% coverage</strong>, then flattens; Brier and ECE worsen. No filter.</p></div>
      <div class="decision-card card green"><div class="tag">No trading claim</div><h3>Full-context BSS = 0</h3><p>Raw BSS <strong>+0.000016</strong> ≈ 0.0000 — effectively parity with climatology. Honest caveat: HistGB ranks the high-vol tail higher (PR-AUC 0.497 vs 0.475).</p></div>
    </div>
    <div class="closing card">
      <div><div class="url">github.com/maxkru92/Advent-of-tabpfn-2026-KC</div><div class="meta">Code · live metrics · cached predictions · charts · official test split 16,800 rows</div></div>
      <div style="text-align:right"><span class="pill green">✓ SECURITY SCAN · OK — 0 FINDINGS</span><div class="meta" style="margin-top:10px">Live TabPFN-4 · live_tabpfn_used: true · model_path="v4_default"</div></div>
    </div>
  </div>
  <div class="footer"><span><span class="live">● LIVE TABPFN-4</span> · live_tabpfn_used: true · model_path="v4_default"</span><span class="mono">DOOR 01 · GO BIG WITH TABPFN-4 · KRUPP CAPITAL</span><span class="progress"><span>06 / 06</span><span class="bar on"></span><span class="bar on"></span><span class="bar on"></span><span class="bar on"></span><span class="bar on"></span><span class="bar on"></span></span></div>
</section>

</body>
</html>
"""


def build_deck_html(chart1_png: Path, chart2_png: Path) -> str:
    for path in (chart1_png, chart2_png):
        if not path.is_file():
            raise FileNotFoundError("Missing chart image: %s" % path)
    chart1 = base64.b64encode(chart1_png.read_bytes()).decode("ascii")
    chart2 = base64.b64encode(chart2_png.read_bytes()).decode("ascii")
    html = DECK_TEMPLATE.replace("__CHART1__", "data:image/png;base64,%s" % chart1)
    html = html.replace("__CHART2__", "data:image/png;base64,%s" % chart2)
    return html


def render_scene_frames(html_text: str, work_dir: Path) -> List[Path]:
    return demo_video.render_scene_frames(html_text, len(SCENES), work_dir)


# ---------------------------------------------------------------------------
# Video assembly (shared helpers)
# ---------------------------------------------------------------------------


def write_concat_file(scene_paths: Sequence[Path], scene_durations: Sequence[float], path: Path) -> None:
    demo_video.write_concat_file(scene_paths, scene_durations, path)


def encode_video(concat_path: Path, voice_wav: Path, out_path: Path, duration: float) -> None:
    demo_video.encode_video(concat_path, voice_wav, out_path, duration)


def probe_video(path: Path) -> Dict[str, Any]:
    return demo_video.probe_video(path, max_duration=MAX_DURATION_SECONDS)


def _format_clock(seconds: float) -> str:
    minutes = int(seconds // 60)
    return "%d:%02d" % (minutes, int(round(seconds - minutes * 60)))


def record_video(
    *,
    out_path: Path,
    metrics_path: Path,
    chart1_path: Path,
    chart2_path: Path,
    voice: str,
    speed: float,
    work_dir: Path,
    model_dir: Optional[Path] = None,
    hex_check: bool = True,
) -> Dict[str, Any]:
    load_live_metrics(metrics_path)
    preflight_environment(voice)

    deck_html = build_deck_html(chart1_path, chart2_path)
    scene_frames = render_scene_frames(deck_html, work_dir)

    clip_paths = synthesize_voice_clips(SCENES, work_dir, voice, speed, model_dir)
    timeline_data, pcm = assemble_voice_track(clip_paths)
    timeline_data["voice"] = voice
    timeline_data["speed"] = speed
    timeline_data["engine"] = "kokoro-onnx"
    (work_dir / "timeline.json").write_text(json.dumps(timeline_data, indent=2), encoding="utf-8")
    voice_wav = work_dir / "voice_track.wav"
    write_wav_mono48k(voice_wav, pcm)

    concat_path = work_dir / "concat.txt"
    write_concat_file(scene_frames, timeline_data["scene_durations"], concat_path)
    encode_video(concat_path, voice_wav, out_path, timeline_data["total_duration"])
    video_info = probe_video(out_path)
    hex_info = demo_video.run_hex_check(out_path, HEX_EXPECTED_TERMS, work_dir) if hex_check else {"available": False}
    return {
        "out_path": out_path,
        "timeline": timeline_data,
        "video": video_info,
        "hex": hex_info,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Record the Door 01 demo video from committed live metrics and KC Terminal charts."
    )
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="Output MP4 path (default: door-01-go-big-tabpfn4/results/demo_video.mp4).")
    parser.add_argument("--metrics", default=str(DEFAULT_METRICS), help="Live metrics.json path.")
    parser.add_argument("--chart1", default=str(DEFAULT_CHART_1), help="Chart 1 PNG (scaling_auc_vs_rows.png).")
    parser.add_argument("--chart2", default=str(DEFAULT_CHART_2), help="Chart 2 PNG (tail_calibration_reliability.png).")
    parser.add_argument("--voice", default=DEFAULT_VOICE, help="Kokoro voice name (default: af_heart).")
    parser.add_argument(
        "--speed",
        type=float,
        default=DEFAULT_SPEED,
        help="Kokoro speaking speed (default: 1.1; 1.0 is slower, higher is faster).",
    )
    parser.add_argument(
        "--model-dir",
        default=None,
        help="Directory for kokoro-v1.0.onnx and voices-v1.0.bin (default: ~/.cache/kokoro-onnx).",
    )
    parser.add_argument("--work-dir", default=None, help="Keep deck.html, frames, voice clips, voice_track.wav, timeline.json and transcript.txt here.")
    parser.add_argument("--no-hex-check", action="store_true", help="Skip the optional `hex transcribe` transcript check.")
    parser.add_argument("--quiet", action="store_true", help="Only print errors and the final summary.")
    args = parser.parse_args(argv)

    if not math.isfinite(args.speed) or args.speed <= 0:
        print("ERROR: --speed must be a positive number.", file=sys.stderr)
        return 2

    temp_dir: Optional[tempfile.TemporaryDirectory[str]] = None
    try:
        if args.work_dir:
            work_dir = Path(args.work_dir)
            if work_dir.exists() and not work_dir.is_dir():
                raise RuntimeError("--work-dir %s exists and is not a directory." % work_dir)
            work_dir.mkdir(parents=True, exist_ok=True)
        else:
            temp_dir = tempfile.TemporaryDirectory(prefix="door01-video-")
            work_dir = Path(temp_dir.name)

        result = record_video(
            out_path=Path(args.out),
            metrics_path=Path(args.metrics),
            chart1_path=Path(args.chart1),
            chart2_path=Path(args.chart2),
            voice=args.voice,
            speed=args.speed,
            work_dir=work_dir,
            model_dir=Path(args.model_dir) if args.model_dir else None,
            hex_check=not args.no_hex_check,
        )
    except (RuntimeError, OSError, ValueError) as exc:
        print("ERROR: %s" % exc, file=sys.stderr)
        return 2
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()

    timeline = result["timeline"]
    video = result["video"]
    out_path = result["out_path"]
    if not args.quiet:
        print("Door 01 demo video recorded: %s" % out_path)
        print("  voice=%s speed=%.2f (kokoro-onnx)" % (args.voice, args.speed))
        print(
            "  scenes starts: "
            + ", ".join("%s (%s)" % (_format_clock(t), label) for t, label in zip(
                timeline["scene_starts"],
                ("title", "dataset", "method", "chart 1", "chart 2", "decision rule"),
            ))
        )
    print(
        "OK: %s — duration=%.2fs size=%.2fMB %dx%d @%dfps h264/aac"
        % (
            out_path,
            video["duration"],
            video["size"] / 1024 / 1024,
            VIDEO_WIDTH,
            VIDEO_HEIGHT,
            VIDEO_FPS,
        )
    )
    hex_info = result.get("hex") or {}
    if hex_info.get("available") and hex_info.get("transcript"):
        print("  hex transcript: %d chars" % len(hex_info["transcript"]))
        if hex_info.get("matched") or hex_info.get("missing"):
            print(
                "  hex terms: %d matched, %d missing%s"
                % (
                    len(hex_info.get("matched") or []),
                    len(hex_info.get("missing") or []),
                    (" — " + ", ".join(hex_info["missing"] or [])) if hex_info.get("missing") else "",
                )
            )
    elif hex_info.get("error"):
        print("  hex transcript check skipped: %s" % hex_info["error"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
