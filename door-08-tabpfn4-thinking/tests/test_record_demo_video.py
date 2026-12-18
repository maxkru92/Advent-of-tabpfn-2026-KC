"""Tests for the Door 08 demo-video generator (no network, model or API calls)."""
from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent
VIDEO_PATH = DOOR_DIR / "src" / "record_demo_video.py"
METRICS_PATH = DOOR_DIR / "results" / "metrics.json"
TIMING_PATH = DOOR_DIR / "results" / "timing.json"
SCRIPT_PATH = DOOR_DIR / "VIDEO_SCRIPT.md"

for path in (str(REPO_ROOT),):
    if path not in sys.path:
        sys.path.insert(0, path)


@pytest.fixture(scope="module")
def video_module():
    name = "door08_record_demo_video"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(VIDEO_PATH))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _metrics():
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def _timing():
    return json.loads(TIMING_PATH.read_text(encoding="utf-8"))


def test_door08_video_constants_and_script_scenes(video_module):
    assert video_module.DEFAULT_VOICE == "af_heart"
    assert video_module.DEFAULT_SPEED == 1.1
    assert video_module.MAX_DURATION_SECONDS == 240.0
    assert video_module.EXPECTED_SCENES == 8
    scenes = video_module.load_scenes(SCRIPT_PATH)
    assert len(scenes) == 8
    assert scenes[0].startswith("Is extra thinking compute worth its latency")
    assert scenes[-1].startswith("This is an honest negative result")


def test_door08_video_metrics_and_timing_pass(video_module):
    metrics = video_module.load_live_metrics(METRICS_PATH)
    timing = video_module.load_timing(TIMING_PATH)
    assert metrics["meta"]["live_tabpfn_used"] is True
    assert timing["mode"] == "live"


def test_door08_video_rejects_drift_and_offline_inputs(video_module, tmp_path):
    offline = _metrics()
    offline["meta"]["execution_mode"] = "offline-demo"
    with pytest.raises(RuntimeError, match="execution_mode=live"):
        video_module.verify_metrics(offline)

    drift = _metrics()
    drift["metrics"]["pooled"]["test"]["thinking_off"]["brier"] = 0.40
    with pytest.raises(RuntimeError, match="no longer matches"):
        video_module.verify_metrics(drift)

    gate = _metrics()
    gate["gate"]["policy"]["enabled_horizons"] = ["0dte"]
    with pytest.raises(RuntimeError, match="enable no horizons"):
        video_module.verify_metrics(gate)

    timing = _timing()
    timing["mode"] = "offline-demo"
    with pytest.raises(RuntimeError, match="mode=live"):
        video_module.verify_timing(timing)

    timing = copy.deepcopy(_timing())
    timing["variants"]["thinking_on_micro"]["fit_seconds"] = 1.0
    with pytest.raises(RuntimeError, match="no longer matches"):
        video_module.verify_timing(timing)

    missing = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError):
        video_module.load_live_metrics(missing)
    bad = tmp_path / "bad.json"
    bad.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(RuntimeError, match="JSON object"):
        video_module.load_live_metrics(bad)


def test_door08_video_deck_html_embeds_charts_and_scenes(video_module):
    html = video_module.build_deck_html(_metrics(), _timing())
    assert html.count('<section class="scene" id="s') == 8
    assert html.count("data:image/png;base64,") == 2
    assert "__CHART" not in html
    assert "enabled_horizons = []" in html
    assert "0.3228" in html and "0.3796" in html and "119.52" in html
    assert "github.com/maxkru92/Advent-of-tabpfn-2026-KC" in html
    assert "SECURITY SCAN" in html
    assert "/Users/" not in html and "/home/" not in html and "file://" not in html


def test_door08_video_script_scene_count_must_match(video_module, tmp_path):
    script = tmp_path / "VIDEO_SCRIPT.md"
    script.write_text(
        '| Time | Visual | Voice-over |\n| --- | --- | --- |\n| 0:00–0:10 | Title | "Only one scene." |\n',
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="expected 8"):
        video_module.load_scenes(script)


def test_door08_video_cli_errors_are_clean(video_module, tmp_path, capsys):
    rc = video_module.main(["--speed", "0"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "ERROR:" in err and "--speed" in err and "Traceback" not in err

    not_a_dir = tmp_path / "workfile"
    not_a_dir.write_text("x", encoding="utf-8")
    rc = video_module.main(["--work-dir", str(not_a_dir)])
    assert rc == 2
    err = capsys.readouterr().err
    assert "ERROR:" in err and "not a directory" in err and "Traceback" not in err

    rc = video_module.main(["--metrics", str(tmp_path / "missing.json"), "--no-hex-check"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "ERROR:" in err and "Missing" in err and "Traceback" not in err
