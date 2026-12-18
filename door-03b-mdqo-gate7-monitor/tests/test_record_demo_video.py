"""Tests for the Door 03b demo-video generator: metrics guard, script scenes, deck HTML, CLI."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]

SPEC = importlib.util.spec_from_file_location("door03b_record_demo_video", DOOR_DIR / "src" / "record_demo_video.py")
video_module = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(video_module)


def _payload() -> dict:
    return json.loads((DOOR_DIR / "results" / "metrics.json").read_text(encoding="utf-8"))


def test_script_scenes_match_video_script_rows():
    scenes = video_module.load_script_scenes(DOOR_DIR / "VIDEO_SCRIPT.md")
    assert len(scenes) == video_module.SCENE_COUNT == 6
    assert all("`" not in scene for scene in scenes)
    assert scenes[0].startswith("Door 03b Track B: a clean risk-control engine")
    assert "v4_default" in scenes[2]


def test_load_live_metrics_passes_and_cache_is_checked():
    payload = video_module.load_live_metrics(DOOR_DIR / "results" / "metrics.json", DOOR_DIR / "results" / "live_cache.npz")
    gate7 = payload["modes"]["MDQO Gate-7 TabPFN-4 Live (P >= 0.58 & U <= 0.25 + P1..P6)"]
    assert gate7["n_pass"] == 0 and gate7["n_trades"] == 0
    assert gate7["gate7_distribution"]["VETO"] == 624


def test_verify_metrics_rejects_offline_and_drift():
    offline = _payload()
    offline["meta"]["execution_mode"] = "offline_demo"
    offline["meta"]["live_tabpfn_used"] = False
    with pytest.raises(RuntimeError, match="execution_mode=live"):
        video_module.verify_metrics(offline)

    drift = _payload()
    raw = drift["modes"]["Unfiltered Raw Signals (No Gate 7)"]["full_test"]
    raw["brier"] = 0.20
    with pytest.raises(RuntimeError, match="no longer matches"):
        video_module.verify_metrics(drift)

    drift = copy.deepcopy(_payload())
    drift["modes"]["MDQO Gate-7 TabPFN-4 Live (P >= 0.58 & U <= 0.25 + P1..P6)"]["n_pass"] = 1
    with pytest.raises(RuntimeError, match="Gate-7 outcome changed"):
        video_module.verify_metrics(drift)

    drift = copy.deepcopy(_payload())
    drift["modes"]["MDQO Gate-7 TabPFN-4 Live (P >= 0.58 & U <= 0.25 + P1..P6)"]["regime_distribution"][
        "P2_REGIME_MACRO_ALARM"
    ] = 500
    with pytest.raises(RuntimeError, match="Regime distribution changed"):
        video_module.verify_metrics(drift)


def test_build_deck_html_embeds_both_charts():
    html = video_module.build_deck_html(video_module.DEFAULT_CHART_1, video_module.DEFAULT_CHART_2)
    assert html.count('class="scene"') == 6
    assert html.count("data:image/png;base64,") == 2
    assert "Gate-7 veto &amp; uncertainty" in html
    assert "Regime telemetry &amp; size caps" in html
    assert "live_cache.npz" not in html
    assert "/Users/" not in html and "file://" not in html
    assert video_module.demo_video.SECURITY_PILL in html
    assert video_module.demo_video.REPO_URL in html


def test_cli_rejects_bad_speed_and_bad_work_dir(tmp_path, capsys):
    rc = video_module.main(["--speed", "0"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "ERROR:" in err and "--speed" in err and "Traceback" not in err

    rc = video_module.main(["--speed", "nan"])
    assert rc == 2
    assert "ERROR:" in capsys.readouterr().err

    workfile = tmp_path / "not-a-dir"
    workfile.write_text("x", encoding="utf-8")
    rc = video_module.main(["--work-dir", str(workfile)])
    assert rc == 2
    err = capsys.readouterr().err
    assert "ERROR:" in err and "not a directory" in err and "Traceback" not in err


def test_constants_and_hex_terms():
    assert video_module.DEFAULT_VOICE == "af_heart"
    assert video_module.DEFAULT_SPEED == 1.1
    assert video_module.MAX_DURATION_SECONDS == 240.0
    assert video_module.HEX_EXPECTED_TERMS
