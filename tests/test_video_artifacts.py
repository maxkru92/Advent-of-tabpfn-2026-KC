"""Artifact checks for the seven committed demo videos (no Kokoro, TTS, or API calls).

Each door's ``results/demo_video.mp4`` must exist, probe as a valid 1920x1080
H.264/AAC video, and match the duration, size in MiB and scene-start list stated
in its ``README.md`` and ``VIDEO_SCRIPT.md``. Scene starts are also compared with
the scene-plan table in ``VIDEO_SCRIPT.md`` and the frozen manifest below; they
are checked as metadata, not decoded from video frames. If ``ffprobe`` is not
installed the artifact tests skip cleanly.
"""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared import demo_video

VIDEO_SPECS = {
    "door-01-go-big-tabpfn4": {
        "duration": 174.2,
        "size_mib": 8.5,
        "scene_starts": ("0:00", "0:07", "0:43", "1:24", "1:48", "2:05", "2:39"),
    },
    "door-03-impress-grandmaster": {
        "duration": 137.7,
        "size_mib": 7.0,
        "scene_starts": ("0:00", "0:09", "0:21", "0:46", "1:41", "2:03"),
    },
    "door-03b-mdqo-gate7-monitor": {
        "duration": 167.0,
        "size_mib": 9.1,
        "scene_starts": ("0:00", "0:13", "0:35", "1:08", "1:53", "2:28"),
    },
    "door-08-tabpfn4-thinking": {
        "duration": 134.8,
        "size_mib": 6.7,
        "scene_starts": ("0:00", "0:11", "0:29", "0:43", "1:03", "1:26", "1:40", "2:02"),
    },
    "door-10-best-predictive-agent": {
        "duration": 127.5,
        "size_mib": 6.3,
        "scene_starts": ("0:00", "0:11", "0:27", "0:43", "1:14", "1:43"),
    },
    "door-15-tabpfn-rel": {
        "duration": 115.4,
        "size_mib": 5.6,
        "scene_starts": ("0:00", "0:07", "0:19", "0:38", "0:50", "1:21", "1:43"),
    },
    "door-17-give-tabby-limbs": {
        "duration": 99.6,
        "size_mib": 5.6,
        "scene_starts": ("0:00", "0:06", "0:16", "0:30", "0:52", "1:17", "1:29"),
    },
}

_DURATION_RE = re.compile(r"—\s*(\d+(?:\.\d+)?)\s*s\b")
_SIZE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*MB\b")
_STARTS_RE = re.compile(r"Scene starts:\s*(.*?)\.(?:\s|$)")
_CLOCK_RE = re.compile(r"\b(\d+:\d{2})\b")


@pytest.fixture(scope="module")
def ffprobe_available() -> bool:
    if shutil.which("ffprobe") is None:
        pytest.skip("ffprobe is not installed on PATH; skipping demo-video artifact checks")
    return True


def _recorded_demo_block(text: str, *, quote: bool) -> str:
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if "**Recorded demo:**" not in line:
            continue
        if quote and not line.lstrip().startswith(">"):
            continue
        parts = []
        cursor = index
        while cursor < len(lines):
            current = lines[cursor]
            if quote:
                if not current.lstrip().startswith(">"):
                    break
                parts.append(current.lstrip()[1:].strip())
            else:
                if not current.strip():
                    break
                parts.append(current.strip())
            cursor += 1
        return " ".join(parts)
    raise AssertionError("No '**Recorded demo:**' block found")


def _plan_scene_starts(script_path: Path) -> tuple[str, ...]:
    rows = demo_video.parse_script_scenes(script_path)
    starts = []
    for row in rows:
        start = row["time"].split("–", 1)[0]
        if start == row["time"]:
            start = row["time"].split("-", 1)[0]
        starts.append(start.strip())
    return tuple(starts)


def test_video_specs_cover_every_committed_demo_video() -> None:
    committed = {path.parents[1].name for path in REPO_ROOT.glob("door-*/results/demo_video.mp4")}
    assert committed == set(VIDEO_SPECS)


@pytest.mark.parametrize("door_name", sorted(VIDEO_SPECS))
def test_demo_video_artifacts_match_docs(door_name: str, ffprobe_available: bool) -> None:
    door_dir = REPO_ROOT / door_name
    mp4_path = door_dir / "results" / "demo_video.mp4"
    assert mp4_path.is_file(), f"missing demo video: {mp4_path}"

    spec = VIDEO_SPECS[door_name]
    video_info = demo_video.probe_video(mp4_path)
    assert video_info["duration"] <= demo_video.MAX_DURATION_SECONDS
    assert round(video_info["duration"], 1) == spec["duration"], (
        f"{door_name}: ffprobe duration {video_info['duration']:.3f}s does not match "
        f"{spec['duration']:.1f}s"
    )
    assert video_info["size"] == mp4_path.stat().st_size
    size_mib = mp4_path.stat().st_size / (1024 * 1024)
    assert round(size_mib, 1) == spec["size_mib"], (
        f"{door_name}: file size {size_mib:.3f} MiB does not match {spec['size_mib']:.1f} MB"
    )

    readme_text = (door_dir / "README.md").read_text(encoding="utf-8")
    script_text = (door_dir / "VIDEO_SCRIPT.md").read_text(encoding="utf-8")
    for label, text, quote in (("README.md", readme_text, False), ("VIDEO_SCRIPT.md", script_text, True)):
        block = _recorded_demo_block(text, quote=quote)
        duration_match = _DURATION_RE.search(block)
        assert duration_match is not None, f"{door_name} {label}: missing recorded duration"
        assert float(duration_match.group(1)) == spec["duration"], (
            f"{door_name} {label}: duration {duration_match.group(1)} != {spec['duration']:.1f}"
        )
        size_match = _SIZE_RE.search(block)
        assert size_match is not None, f"{door_name} {label}: missing recorded size"
        assert float(size_match.group(1)) == spec["size_mib"], (
            f"{door_name} {label}: size {size_match.group(1)} MB != {spec['size_mib']:.1f} MB"
        )
        starts_match = _STARTS_RE.search(block)
        assert starts_match is not None, f"{door_name} {label}: missing 'Scene starts' list"
        starts = tuple(_CLOCK_RE.findall(starts_match.group(1)))
        assert starts == spec["scene_starts"], (
            f"{door_name} {label}: scene starts {starts} != {spec['scene_starts']}"
        )

    assert _plan_scene_starts(door_dir / "VIDEO_SCRIPT.md") == spec["scene_starts"], (
        f"{door_name}: VIDEO_SCRIPT.md scene-plan times do not match recorded scene starts"
    )
