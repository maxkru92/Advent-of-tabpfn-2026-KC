"""Tests for the Door 15 demo video generator (no network, no model calls)."""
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

from shared import demo_video  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    "door15_record_demo_video", DOOR_DIR / "src" / "record_demo_video.py"
)
assert _SPEC is not None and _SPEC.loader is not None
video_module = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(video_module)


@pytest.fixture(scope="module")
def payload():
    return json.loads((DOOR_DIR / "results" / "metrics.json").read_text(encoding="utf-8"))


def test_verify_metrics_accepts_committed_live_payload(payload):
    video_module.verify_metrics(payload)


def test_verify_metrics_rejects_offline_and_drift(payload):
    drift = copy.deepcopy(payload)
    drift["meta"]["execution_mode"] = "offline_demo"
    with pytest.raises(RuntimeError, match="live metrics.json"):
        video_module.verify_metrics(drift)

    drift = copy.deepcopy(payload)
    drift["meta"]["live_tabpfn_used"] = False
    with pytest.raises(RuntimeError, match="live_tabpfn_used"):
        video_module.verify_metrics(drift)

    drift = copy.deepcopy(payload)
    drift["meta"]["surrogate_engine"] = "seeded_surrogate"
    with pytest.raises(RuntimeError, match="offline-demo"):
        video_module.verify_metrics(drift)

    drift = copy.deepcopy(payload)
    drift["arms"]["tabpfn_rel"]["metrics"]["pr_auc"] = 0.39
    with pytest.raises(RuntimeError, match="no longer matches"):
        video_module.verify_metrics(drift)

    drift = copy.deepcopy(payload)
    drift["leakage_inflation"]["roc_auc_delta"] = 0.2
    with pytest.raises(RuntimeError, match="no longer matches"):
        video_module.verify_metrics(drift)

    drift = copy.deepcopy(payload)
    drift["dataset"]["splits"]["test"] = 600
    with pytest.raises(RuntimeError, match="Split counts"):
        video_module.verify_metrics(drift)

    drift = copy.deepcopy(payload)
    drift["relational_schema"]["row_counts"]["market_sessions"] = 1
    with pytest.raises(RuntimeError, match="row counts"):
        video_module.verify_metrics(drift)

    drift = copy.deepcopy(payload)
    drift["arms"]["leaky_naive_join"]["eligible_for_decision"] = True
    with pytest.raises(RuntimeError, match="excluded"):
        video_module.verify_metrics(drift)


def test_script_narration_matches_scene_count():
    rows = demo_video.parse_script_scenes(DOOR_DIR / "VIDEO_SCRIPT.md")
    assert len(rows) == video_module.EXPECTED_SCENES == len(video_module.SCENE_LABELS) == 7
    assert video_module.load_script_scenes(DOOR_DIR / "VIDEO_SCRIPT.md") == [row["narration"] for row in rows]


def test_script_scene_count_mismatch_raises(tmp_path):
    script = tmp_path / "VIDEO_SCRIPT.md"
    script.write_text('# Door 15\n| 0:00–0:08 | Title | "Only one scene." |\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="narrated scene rows"):
        video_module.load_script_scenes(script)


def test_build_deck_html_embeds_chart_and_all_scenes():
    html = video_module.build_deck_html(video_module.DEFAULT_CHART)
    assert html.count('class="scene"') == 7
    for index in range(1, 8):
        assert 'id="s%d"' % index in html
    assert "data:image/png;base64," in html
    assert "five-arm relational comparison chart" in html
    assert "SECURITY SCAN" in html and demo_video.REPO_URL in html
    assert "TabPFN-Rel" in html and "Leaky-Naive-SQL-Join" in html
    assert "GEX proxy disclosure" in html
    assert "/Users/" not in html and "/home/" not in html and "file://" not in html


def test_build_deck_html_missing_chart_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        video_module.build_deck_html(tmp_path / "missing.png")


def test_load_live_metrics_missing_and_bad_json(tmp_path):
    with pytest.raises(FileNotFoundError):
        video_module.load_live_metrics(tmp_path / "missing.json")
    bad = tmp_path / "metrics.json"
    bad.write_text(json.dumps({"meta": {}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="live metrics.json|missing or has malformed"):
        video_module.load_live_metrics(bad)


def test_cli_speed_and_workdir_errors_are_clean(tmp_path, capsys):
    assert video_module.main(["--speed", "0"]) == 2
    err = capsys.readouterr().err
    assert "ERROR:" in err and "--speed" in err and "Traceback" not in err

    assert video_module.main(["--speed", "nan"]) == 2
    assert "--speed" in capsys.readouterr().err

    not_a_dir = tmp_path / "workfile"
    not_a_dir.write_text("x", encoding="utf-8")
    assert video_module.main(["--work-dir", str(not_a_dir)]) == 2
    err = capsys.readouterr().err
    assert "ERROR:" in err and "Traceback" not in err and "not a directory" in err

    assert video_module.main(["--metrics", str(tmp_path / "missing.json"), "--work-dir", str(tmp_path / "w")]) == 2
    err = capsys.readouterr().err
    assert "ERROR:" in err and "Traceback" not in err


def test_cli_passes_parsed_scenes_and_constants(monkeypatch, tmp_path, capsys):
    captured = {}

    def _fake_record_demo(**kwargs):
        captured.update(kwargs)
        return {
            "out_path": kwargs["out_path"],
            "timeline": {"scene_starts": [0.25 + i for i in range(7)], "total_duration": 10.0},
            "video": {"duration": 10.0, "size": 1024},
            "hex": {"available": False},
        }

    monkeypatch.setattr(video_module, "load_live_metrics", lambda path: {})
    monkeypatch.setattr(demo_video, "record_demo", _fake_record_demo)
    rc = video_module.main(["--work-dir", str(tmp_path / "work"), "--out", str(tmp_path / "out.mp4"), "--quiet"])
    assert rc == 0
    assert captured["voice"] == "af_heart" == video_module.DEFAULT_VOICE
    assert captured["speed"] == 1.1 == video_module.DEFAULT_SPEED
    assert captured["max_duration"] == 240.0
    assert len(captured["scenes"]) == 7
    assert captured["expected_terms"] == video_module.HEX_EXPECTED_TERMS
    assert captured["hex_check"] is True
    assert "OK:" in capsys.readouterr().out

    rc = video_module.main(
        ["--work-dir", str(tmp_path / "work2"), "--out", str(tmp_path / "out2.mp4"), "--quiet", "--no-hex-check"]
    )
    assert rc == 0 and captured["hex_check"] is False
