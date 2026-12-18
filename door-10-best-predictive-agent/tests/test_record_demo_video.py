"""Tests for the Door 10 demo video generator (no network, model or browser calls)."""
from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_SPEC = importlib.util.spec_from_file_location(
    "door10_record_demo_video", DOOR_DIR / "src" / "record_demo_video.py"
)
assert _SPEC is not None and _SPEC.loader is not None
video = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(video)


def _metrics():
    return video.load_live_metrics(DOOR_DIR / "results" / "metrics.json")


def test_video_script_matches_live_metrics_and_transcript():
    assert video.DEFAULT_VOICE == "af_heart"
    assert video.DEFAULT_SPEED == 1.1
    assert video.MAX_DURATION_SECONDS == 240.0
    assert video.TOTAL_TESTS == 32
    metrics = _metrics()
    transcript = video.load_demo_transcript(DOOR_DIR / "results" / "demo_transcript.json", metrics)
    video.verify_metrics(metrics, transcript)
    rows = video.demo_video.parse_script_scenes(DOOR_DIR / "VIDEO_SCRIPT.md")
    scenes = video.load_scenes(DOOR_DIR / "VIDEO_SCRIPT.md")
    assert len(rows) == 6 and len(scenes) == 6
    assert scenes[0].startswith("Can an agent route a quant question")
    assert [row["time"].split("–")[0] for row in rows] == ["0:00", "0:11", "0:27", "0:43", "1:14", "1:43"]


def test_verify_metrics_rejects_offline_and_drift():
    payload = json.loads((DOOR_DIR / "results" / "metrics.json").read_text(encoding="utf-8"))
    transcript = json.loads((DOOR_DIR / "results" / "demo_transcript.json").read_text(encoding="utf-8"))

    offline = copy.deepcopy(payload)
    offline["meta"]["execution_mode"] = "offline-demo"
    offline["meta"]["live_tabpfn_used"] = False
    with pytest.raises(RuntimeError, match="live metrics.json"):
        video.verify_metrics(offline)

    surrogate = copy.deepcopy(payload)
    surrogate["meta"]["offline_surrogate"] = True
    with pytest.raises(RuntimeError, match="offline-demo surrogate"):
        video.verify_metrics(surrogate)

    drift = copy.deepcopy(payload)
    drift["models"]["tabpfn4_live"]["brier"] = 0.2500
    with pytest.raises(RuntimeError, match="no longer matches"):
        video.verify_metrics(drift)

    lofo_drift = copy.deepcopy(payload)
    lofo_drift["lofo_global_drivers"][0]["feature"] = "vix9d"
    with pytest.raises(RuntimeError, match="LOFO drivers"):
        video.verify_metrics(lofo_drift)

    transcript_drift = copy.deepcopy(transcript)
    transcript_drift["queries"][0]["answer"]["value"] = 21.0
    with pytest.raises(RuntimeError, match="lookup.value"):
        video.verify_metrics(payload, transcript_drift)

    transcript_offline = copy.deepcopy(transcript)
    transcript_offline["mode"] = "offline-demo"
    with pytest.raises(RuntimeError, match="live transcript"):
        video.verify_metrics(payload, transcript_offline)


def test_build_deck_html_embeds_chart_and_scene_facts():
    metrics = _metrics()
    transcript = video.load_demo_transcript(DOOR_DIR / "results" / "demo_transcript.json", metrics)
    rows = video.demo_video.parse_script_scenes(DOOR_DIR / "VIDEO_SCRIPT.md")
    html = video.build_deck_html(
        metrics, transcript, DOOR_DIR / "results" / "agent_prediction_output.png", rows
    )
    assert html.startswith("<!DOCTYPE html>")
    assert html.count('<section class="scene"') == 6
    assert "data:image/png;base64," in html
    assert "ES 0DTE W4" in html
    assert "22.32" in html and "624" in html
    assert "25 / 25" in html and "5 / 5" in html
    assert "8 / 25" in html and "0 / 5" in html
    assert "32 tests passed" in html
    assert "OK — 0 FINDINGS" in html
    assert video.demo_video.REPO_URL in html
    assert "TABPFN_TOKEN" not in html and "TABPFN_API_KEY" not in html
    with pytest.raises(RuntimeError, match="Deck expects 6"):
        video.build_deck_html(metrics, transcript, DOOR_DIR / "results" / "agent_prediction_output.png", rows[:5])


def test_cli_errors_are_clean(tmp_path, capsys):
    rc = video.main(["--speed", "0"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "ERROR:" in err and "--speed" in err and "Traceback" not in err

    rc = video.main(["--speed", "nan"])
    assert rc == 2
    assert "ERROR:" in capsys.readouterr().err

    workfile = tmp_path / "workfile"
    workfile.write_text("x", encoding="utf-8")
    rc = video.main(["--work-dir", str(workfile)])
    assert rc == 2
    err = capsys.readouterr().err
    assert "ERROR:" in err and "not a directory" in err and "Traceback" not in err

    rc = video.main(["--work-dir", str(tmp_path / "w"), "--script", str(tmp_path / "missing.md")])
    assert rc == 2
    err = capsys.readouterr().err
    assert "ERROR:" in err and "Traceback" not in err
