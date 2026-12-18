"""Tests for the shared demo-video helpers: TTS normalization, script parsing, hex check, deck HTML."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared import demo_video, tts_voice


def test_normalize_narration_fixes_technical_terms():
    text = "PR-AUC and ROC-AUC beat HistGB; TabPFN-4 with Brier and recency weighting; TabPFN-Rel."
    assert tts_voice.normalize_narration(text) == (
        "P R A U C and R O C A U C beat Hist G B; Tab P F N four with Bryer and reesency weighting; Tab P F N Rell."
    )
    assert tts_voice.normalize_narration("P_win and IV/RV with IV and RV drivers") == (
        "P win and I V over R V with I V and R V drivers"
    )
    assert tts_voice.normalize_narration(
        "`v4_default` with LightGBM, NaN-drift and native-NaN; preflight; door15; 0.5 s; 1365 ms; 20 Hz"
    ) == (
        "v four default with Light G B M, nan drift and native-nan; pre-flight; door 15; "
        "0.5 seconds; 1365 milliseconds; 20 hertz"
    )
    assert tts_voice.normalize_narration("Recency arm") == "Reesency arm"
    assert tts_voice.normalize_narration("HistGradientBoosting baseline") == "Hist Gradient Boosting baseline"
    assert tts_voice.normalize_narration("no technical terms here") == "no technical terms here"


def test_parse_script_scenes_reads_door01_script():
    rows = demo_video.parse_script_scenes(REPO_ROOT / "door-01-go-big-tabpfn4" / "VIDEO_SCRIPT.md")
    assert len(rows) == 6
    assert rows[0]["time"] == "0:00–0:10"
    assert rows[0]["narration"].startswith("Can TabPFN-4 scale")


def test_parse_script_scenes_empty_raises(tmp_path):
    script = tmp_path / "VIDEO_SCRIPT.md"
    script.write_text("# Empty\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="No narrated scene rows"):
        demo_video.parse_script_scenes(script)


def test_run_hex_check_matches_loose_spelling(tmp_path, monkeypatch):
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"x")
    monkeypatch.setattr(demo_video, "hex_available", lambda: True)
    monkeypatch.setattr(
        demo_video,
        "hex_transcribe",
        lambda path, timeout=900: "It hears PR AUC, ROCAUC, HIST GB, re-essency and reessency.",
    )
    info = demo_video.run_hex_check(
        video, ("PR AUC", "ROC AUC", "HIST GB", "reessency", "Bryer"), work_dir=tmp_path
    )
    assert info["available"] is True
    assert info["matched"] == ["PR AUC", "ROC AUC", "HIST GB", "reessency"]
    assert info["missing"] == ["Bryer"]
    assert "re-essency" in (tmp_path / "transcript.txt").read_text(encoding="utf-8")

    monkeypatch.setattr(demo_video, "hex_available", lambda: False)
    skipped = demo_video.run_hex_check(video, ("PR AUC",))
    assert skipped["available"] is False
    assert skipped["missing"] == ["PR AUC"]


def test_scene_kit_builds_deck_html():
    sections = [
        demo_video.scene_section(
            1,
            2,
            right="Door 01 / 08 · Test",
            heading="Heading",
            subheading="Subheading",
            body_html=demo_video.metric_cards([("42", "rows"), ("0.501", "PR-AUC")]),
            pill_html=demo_video.pill("● LIVE TABPFN-4"),
            footer_center="OFFICIAL TEST SPLIT",
        ),
        demo_video.scene_section(
            2,
            2,
            right="Door 01 / 08 · End",
            heading="Takeaway",
            subheading="",
            body_html=demo_video.closing_block("test meta"),
        ),
    ]
    html = demo_video.deck_html("Door 01 test deck", sections)
    assert html.startswith("<!DOCTYPE html>")
    assert '<section class="scene" id="s1">' in html
    assert "01 / 02" in html and "02 / 02" in html
    assert "metric-card" in html and "SECURITY SCAN" in html
    assert demo_video.REPO_URL in html
