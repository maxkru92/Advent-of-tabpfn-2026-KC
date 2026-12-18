"""Door 17 demo-video generator tests: metrics validation, deck HTML, script scenes, CLI guards."""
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

_SPEC = importlib.util.spec_from_file_location("door17_record_demo_video", DOOR_DIR / "src" / "record_demo_video.py")
assert _SPEC is not None and _SPEC.loader is not None
video_module = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(video_module)

RESULTS = DOOR_DIR / "results"


def _metrics() -> dict:
    return json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))


def _timing() -> dict:
    return json.loads((RESULTS / "timing.json").read_text(encoding="utf-8"))


def _cache_meta() -> dict:
    return json.loads((RESULTS / "live_cache_meta.json").read_text(encoding="utf-8"))


def test_constants_and_hex_terms() -> None:
    assert video_module.DEFAULT_VOICE == "af_heart"
    assert video_module.DEFAULT_SPEED == 1.1
    assert video_module.MAX_DURATION_SECONDS == 240.0
    assert video_module.EXPECTED_SCENES == 7
    assert len(video_module.SCENE_LABELS) == 7
    assert video_module.HEX_EXPECTED_TERMS


def test_verify_metrics_accepts_live_and_rejects_offline_or_drift(tmp_path) -> None:
    payload = _metrics()
    video_module.verify_metrics(payload)

    offline = copy.deepcopy(payload)
    offline["meta"]["mode"] = "offline_demo"
    with pytest.raises(RuntimeError, match="meta.mode=live"):
        video_module.verify_metrics(offline)

    unproven = copy.deepcopy(payload)
    unproven["meta"]["verified_live"] = False
    with pytest.raises(RuntimeError, match="verified_live=true"):
        video_module.verify_metrics(unproven)

    drift = copy.deepcopy(payload)
    drift["arms"]["ridge_baseline"]["control"]["mean_episode_reward"] = 60.0
    with pytest.raises(RuntimeError, match="ridge_baseline.reward"):
        video_module.verify_metrics(drift)

    drift = copy.deepcopy(payload)
    drift["warning"]["brier"] = 0.05
    with pytest.raises(RuntimeError, match="warning.brier"):
        video_module.verify_metrics(drift)

    drift = copy.deepcopy(payload)
    drift["arms"]["leaky_future_trap"]["eligible_for_decision"] = True
    with pytest.raises(RuntimeError, match="leaky_future_trap eligibility"):
        video_module.verify_metrics(drift)

    with pytest.raises(FileNotFoundError):
        video_module.load_live_metrics(RESULTS / "does_not_exist.json")

    bad = copy.deepcopy(payload)
    del bad["warning"]["brier"]
    bad_path = tmp_path / "bad_metrics.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(RuntimeError, match="warning.brier"):
        video_module.load_live_metrics(bad_path)

    invalid_path = tmp_path / "invalid.json"
    invalid_path.write_text("{not json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Invalid metrics.json JSON"):
        video_module.load_live_metrics(invalid_path)

    list_path = tmp_path / "list.json"
    list_path.write_text("[]", encoding="utf-8")
    with pytest.raises(RuntimeError, match="must contain a JSON object"):
        video_module.load_live_metrics(list_path)


def test_verify_timing_accepts_live_and_rejects_drift() -> None:
    timing = _timing()
    cache_meta = _cache_meta()
    video_module.verify_timing(timing, cache_meta)

    offline = copy.deepcopy(timing)
    offline["mode"] = "offline_demo"
    with pytest.raises(RuntimeError, match="not the live run"):
        video_module.verify_timing(offline, cache_meta)

    drift = copy.deepcopy(timing)
    drift["live_predict_calls"] = 200
    with pytest.raises(RuntimeError, match="254 live predict calls"):
        video_module.verify_timing(drift, cache_meta)

    drift = copy.deepcopy(timing)
    drift["headline"]["warm_predict_step_ms"] = 900.0
    with pytest.raises(RuntimeError, match="warm_predict_step_ms"):
        video_module.verify_timing(drift, cache_meta)

    gif_drift = copy.deepcopy(cache_meta)
    gif_drift["gif_unadapted_steps"] = 30
    with pytest.raises(RuntimeError, match="GIF unadapted steps"):
        video_module.verify_timing(timing, gif_drift)

    with pytest.raises(FileNotFoundError):
        video_module.load_live_timing(RESULTS / "does_not_exist.json", RESULTS / "live_cache_meta.json")


def test_build_deck_html_embeds_artifacts_and_seven_scenes() -> None:
    html = video_module.build_deck_html(
        RESULTS / "sim_surface_adaptation.png",
        RESULTS / "fall_warning_calibration.png",
        RESULTS / "tabby_quadruped_control.gif",
    )
    assert html.count('<section class="scene"') == 7
    assert "data:image/png;base64," in html
    assert "data:image/gif;base64," in html
    for needle in (
        "Door 17 —",
        "Give Tabby",
        "TabPFN-4",
        "Ridge baseline",
        "z_future_5",
        "TRAP",
        "test_gust_3100",
        "OK — 0 FINDINGS",
        "90-STEP TARGET",
        "verified_live: true",
        demo_video.REPO_URL,
    ):
        assert needle in html
    assert "/Users/" not in html and "file://" not in html
    assert html.count("data:image/png;base64,") == 2

    with pytest.raises(FileNotFoundError):
        video_module.build_deck_html(
            RESULTS / "missing_chart.png",
            RESULTS / "fall_warning_calibration.png",
            RESULTS / "tabby_quadruped_control.gif",
        )


def test_script_scenes_match_expected_count(tmp_path) -> None:
    rows = demo_video.parse_script_scenes(DOOR_DIR / "VIDEO_SCRIPT.md")
    assert len(rows) == video_module.EXPECTED_SCENES == 7
    assert rows[0]["narration"].startswith("Door 17 gives a simulated quadruped")
    assert any("test_gust_3100" in row["narration"] for row in rows)
    assert any("Leaky" in row["visual"] or "TRAP" in row["visual"] for row in rows)

    short_script = tmp_path / "VIDEO_SCRIPT.md"
    short_script.write_text(
        '| Time | Visual | Voice-over |\n| --- | --- | --- |\n| 0:00–0:08 | Title | "Only one scene." |\n',
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="expected 7"):
        video_module.record_video(
            out_path=tmp_path / "out.mp4",
            metrics_path=RESULTS / "metrics.json",
            timing_path=RESULTS / "timing.json",
            cache_meta_path=RESULTS / "live_cache_meta.json",
            script_path=short_script,
            chart1_path=RESULTS / "sim_surface_adaptation.png",
            chart2_path=RESULTS / "fall_warning_calibration.png",
            gif_path=RESULTS / "tabby_quadruped_control.gif",
            voice="af_heart",
            speed=1.1,
            work_dir=tmp_path / "work",
        )


def test_cli_errors_are_clean(tmp_path, capsys) -> None:
    for speed in ("0", "-1", "nan"):
        rc = video_module.main(["--speed", speed])
        assert rc == 2
        err = capsys.readouterr().err
        assert "ERROR:" in err and "--speed" in err and "Traceback" not in err

    not_a_dir = tmp_path / "workfile"
    not_a_dir.write_text("x", encoding="utf-8")
    rc = video_module.main(["--work-dir", str(not_a_dir)])
    assert rc == 2
    err = capsys.readouterr().err
    assert "ERROR:" in err and "not a directory" in err and "Traceback" not in err

    bad_metrics = tmp_path / "metrics_offline.json"
    payload = _metrics()
    payload["meta"]["mode"] = "offline_demo"
    bad_metrics.write_text(json.dumps(payload), encoding="utf-8")
    rc = video_module.main(["--metrics", str(bad_metrics), "--work-dir", str(tmp_path / "work")])
    assert rc == 2
    err = capsys.readouterr().err
    assert "ERROR:" in err and "meta.mode=live" in err and "Traceback" not in err
