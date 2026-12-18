"""Tests for the Door 03 demo-video generator (no network or model calls)."""
from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent
for _path in (str(REPO_ROOT), str(DOOR_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

_MODULE_NAME = "door03_record_demo_video"


def _load_module() -> Any:
    if _MODULE_NAME in sys.modules:
        return sys.modules[_MODULE_NAME]
    path = DOOR_DIR / "src" / "record_demo_video.py"
    spec = importlib.util.spec_from_file_location(_MODULE_NAME, str(path))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[_MODULE_NAME] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def video_module() -> Any:
    return _load_module()


@pytest.fixture(scope="module")
def live_payload() -> Any:
    return json.loads((DOOR_DIR / "results" / "metrics.json").read_text(encoding="utf-8"))


def test_constants_and_script_scene_count(video_module):
    assert video_module.DEFAULT_VOICE == "af_heart"
    assert video_module.DEFAULT_SPEED == 1.1
    assert video_module.MAX_DURATION_SECONDS == 240.0
    assert video_module.EXPECTED_SCENES == 6
    assert video_module.HEX_EXPECTED_TERMS
    rows = video_module.load_script_scenes()
    assert len(rows) == 6
    assert all(row["narration"] for row in rows)


def test_verify_metrics_accepts_live_and_rejects_drift(video_module, live_payload):
    video_module.verify_metrics(live_payload)

    offline = copy.deepcopy(live_payload)
    offline["meta"]["execution_mode"] = "offline_demo"
    with pytest.raises(RuntimeError, match="execution_mode=live"):
        video_module.verify_metrics(offline)

    offline_flag = copy.deepcopy(live_payload)
    offline_flag["meta"]["offline_surrogate"] = True
    with pytest.raises(RuntimeError, match="offline-demo surrogate"):
        video_module.verify_metrics(offline_flag)

    drift = copy.deepcopy(live_payload)
    drift["champion_test"]["pr_auc"] = 0.40
    with pytest.raises(RuntimeError, match="metrics.json drift at champion_test.pr_auc"):
        video_module.verify_metrics(drift)

    gate = copy.deepcopy(live_payload)
    gate["rounds"][2]["gate"]["passed"] = True
    with pytest.raises(RuntimeError, match="Gate outcome changed for R2"):
        video_module.verify_metrics(gate)

    weights = copy.deepcopy(live_payload)
    weights["ensemble_selection"]["weights"]["tabpfn4_raw_native"] = 0.70
    with pytest.raises(RuntimeError, match="ensemble weight tabpfn4_raw_native"):
        video_module.verify_metrics(weights)


def test_load_live_metrics_rejects_missing_fields(video_module, tmp_path, live_payload):
    broken = copy.deepcopy(live_payload)
    del broken["rounds"][0]["validation"]["brier"]
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(RuntimeError, match="missing or has malformed fields"):
        video_module.load_live_metrics(path)

    missing_signal = copy.deepcopy(live_payload)
    del missing_signal["latest_signal"]
    signal_path = tmp_path / "metrics_no_signal.json"
    signal_path.write_text(json.dumps(missing_signal), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Latest signal"):
        video_module.load_live_metrics(signal_path)
    with pytest.raises(FileNotFoundError):
        video_module.load_live_metrics(tmp_path / "does_not_exist.json")


def test_verify_script_numbers_catches_narration_drift(video_module, live_payload):
    rows = video_module.load_script_scenes()
    video_module.verify_script_numbers(rows, live_payload)
    drifted = [dict(row) for row in rows]
    drifted[3]["narration"] = drifted[3]["narration"].replace("0.681", "0.700")
    with pytest.raises(RuntimeError, match="no longer matches metrics.json"):
        video_module.verify_script_numbers(drifted, live_payload)


def test_build_deck_html_has_six_scenes_and_embedded_chart(video_module, live_payload, tmp_path):
    rows = video_module.load_script_scenes()
    html = video_module.build_deck_html(live_payload, video_module.DEFAULT_CHART, rows)
    assert html.count('<section class="scene"') == 6
    assert "data:image/png;base64," in html
    assert "Door 03" in html and "Impress the Grandmaster" in html
    assert "Autofit progression" in html and "0.6815" in html and "0.4295" in html
    assert "+0.0832" in html and "ELEVATED VOL EXPANSION RISK" in html
    assert "OK — 0 FINDINGS" in html
    assert "DRY-RUN" in html

    with pytest.raises(FileNotFoundError, match="Missing chart image"):
        video_module.build_deck_html(live_payload, tmp_path / "missing.png", rows)


def test_cli_errors_are_clean(video_module, tmp_path, capsys):
    rc = video_module.main(["--speed", "0"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "ERROR:" in err and "--speed" in err

    rc = video_module.main(["--speed", "nan"])
    assert rc == 2
    assert "ERROR:" in capsys.readouterr().err

    workfile = tmp_path / "workfile"
    workfile.write_text("x", encoding="utf-8")
    rc = video_module.main(["--work-dir", str(workfile)])
    assert rc == 2
    err = capsys.readouterr().err
    assert "ERROR:" in err and "not a directory" in err and "Traceback" not in err
