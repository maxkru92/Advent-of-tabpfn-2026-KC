#!/usr/bin/env python3
"""Shared pipeline and KC Terminal scene kit for the demo videos.

Every door's ``src/record_demo_video.py`` uses this module so all videos share
one look, one timeline layout and one voice pipeline:

- per-scene voice clips from :mod:`shared.tts_voice` (Kokoro-82M, natural pace),
- 48 kHz mono PCM timeline assembly and 1920x1080 H.264/AAC encoding via ffmpeg,
- Playwright screenshots of ``.scene`` sections in a self-contained HTML deck,
- optional transcript check with the local ``hex transcribe`` CLI when ``hex``
  is on PATH (non-fatal by default: it reports matched and missing terms;
  ``--strict-hex`` turns a missing term or unavailable check into exit code 2).

The scene kit provides the KC Terminal CSS (tokens, top bar, footer with
progress bars, cards, metric strip, chart grid, closing card) and small HTML
helpers. Door scripts supply their narration (from ``VIDEO_SCRIPT.md``) and
scene bodies, and validate their committed metrics before recording.
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from . import tts_voice

LEAD_IN = 0.25
PRE_VOICE = 0.10
POST_VOICE = 0.10
SAMPLE_RATE = 48000
MAX_DURATION_SECONDS = 240.0
VIDEO_WIDTH = 1920
VIDEO_HEIGHT = 1080
VIDEO_FPS = 30
REPO_URL = "github.com/maxkru92/Advent-of-tabpfn-2026-KC"
SECURITY_PILL = "✓ SECURITY SCAN · OK — 0 FINDINGS"
DEFAULT_FOOTER_LIVE = '● LIVE TABPFN-4 · live_tabpfn_used: true · model_path="v4_default"'


# ---------------------------------------------------------------------------
# Voice timeline + video encoding
# ---------------------------------------------------------------------------


def png_dimensions(path: Path) -> Tuple[int, int]:
    with path.open("rb") as handle:
        header = handle.read(24)
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError("Invalid PNG produced: %s" % path)
    return struct.unpack(">II", header[16:24])


def probe_duration(path: Path) -> float:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError("ffprobe failed for %s: %s" % (path, proc.stderr.strip()))
    return float(proc.stdout.strip())


def read_wav_mono48k(path: Path) -> bytes:
    with wave.open(str(path), "rb") as handle:
        if handle.getframerate() != SAMPLE_RATE or handle.getnchannels() != 1 or handle.getsampwidth() != 2:
            raise RuntimeError(
                "%s must be 48 kHz mono 16-bit PCM (got %d Hz, %d ch, %d bytes/sample)."
                % (path, handle.getframerate(), handle.getnchannels(), handle.getsampwidth())
            )
        return handle.readframes(handle.getnframes())


def assemble_voice_track(
    clip_paths: Sequence[Path],
    *,
    expected_scenes: Optional[int] = None,
    lead_in: float = LEAD_IN,
    pre_voice: float = PRE_VOICE,
    post_voice: float = POST_VOICE,
    max_duration: float = MAX_DURATION_SECONDS,
    default_speed: float = tts_voice.DEFAULT_SPEED,
    probe=probe_duration,
) -> Tuple[Dict[str, Any], bytes]:
    """Build the PCM timeline from per-scene WAV clips and return (timeline, pcm)."""
    expected = len(clip_paths) if expected_scenes is None else expected_scenes
    if len(clip_paths) != expected:
        raise ValueError("Expected %d voice clips, got %d." % (expected, len(clip_paths)))
    if lead_in < 0 or pre_voice < 0 or post_voice < 0:
        raise ValueError("Timing paddings must be non-negative.")

    durations = [probe(Path(path)) for path in clip_paths]
    scene_durations = [dur + pre_voice + post_voice for dur in durations]
    lead_frames = int(round(lead_in * SAMPLE_RATE))
    timeline = bytearray(b"\x00\x00" * lead_frames)
    voice_starts: List[float] = []
    for index, (clip_path, scene_dur) in enumerate(zip(clip_paths, scene_durations), start=1):
        pcm = read_wav_mono48k(Path(clip_path))
        pre_frames = int(round(pre_voice * SAMPLE_RATE))
        voice_starts.append(lead_in + sum(scene_durations[: index - 1]) + pre_voice)
        timeline.extend(b"\x00\x00" * pre_frames)
        timeline.extend(pcm)
        audio_frames = len(pcm) // 2
        remaining = int(round(scene_dur * SAMPLE_RATE)) - pre_frames - audio_frames
        if remaining < 0:
            raise RuntimeError("Scene %d timing underflow (%d frames)." % (index, remaining))
        timeline.extend(b"\x00\x00" * remaining)

    total_duration = len(timeline) / 2 / SAMPLE_RATE
    if total_duration > max_duration:
        raise RuntimeError(
            "Narration produces %.2f s, above the %.0f s hard cap in VIDEO_SCRIPT.md. "
            "Shorten the script or adjust --speed (default %.2f)." % (total_duration, max_duration, default_speed)
        )

    scene_starts = [lead_in + sum(scene_durations[:i]) for i in range(len(scene_durations))]
    timeline_data: Dict[str, Any] = {
        "voice": None,
        "audio_durations": durations,
        "lead_in": lead_in,
        "pre_voice": pre_voice,
        "post_voice": post_voice,
        "scene_durations": scene_durations,
        "scene_starts": scene_starts,
        "voice_starts": voice_starts,
        "total_duration": total_duration,
    }
    return timeline_data, bytes(timeline)


def write_wav_mono48k(path: Path, pcm: bytes) -> None:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm)


def write_concat_file(scene_paths: Sequence[Path], scene_durations: Sequence[float], path: Path) -> None:
    if len(scene_paths) != len(scene_durations):
        raise ValueError("scene_paths and scene_durations must have the same length.")
    lines: List[str] = []
    for frame_path, duration in zip(scene_paths, scene_durations):
        lines.append("file '%s'" % frame_path.resolve().as_posix().replace("'", "'\\''"))
        lines.append("duration %.6f" % duration)
    lines.append("file '%s'" % scene_paths[-1].resolve().as_posix().replace("'", "'\\''"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def encode_video(concat_path: Path, voice_wav: Path, out_path: Path, duration: float) -> None:
    """Encode to a temporary sibling MP4 and atomically replace out_path on success."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=out_path.stem + ".", suffix=".tmp.mp4", dir=str(out_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_path),
                "-i",
                str(voice_wav),
                "-vf",
                "fps=%d,format=yuv420p" % VIDEO_FPS,
                "-c:v",
                "libx264",
                "-preset",
                "slow",
                "-crf",
                "16",
                "-profile:v",
                "high",
                "-level",
                "4.2",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                str(SAMPLE_RATE),
                "-ac",
                "2",
                "-movflags",
                "+faststart",
                "-t",
                "%.6f" % duration,
                str(tmp_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            tail = "\n".join(proc.stderr.strip().splitlines()[-12:])
            raise RuntimeError("ffmpeg encode failed (exit %d):\n%s" % (proc.returncode, tail))
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def probe_video(path: Path, *, max_duration: float = MAX_DURATION_SECONDS) -> Dict[str, Any]:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration,size:stream=codec_name,codec_type,width,height,pix_fmt,sample_rate,channels,r_frame_rate",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError("ffprobe failed for %s: %s" % (path, proc.stderr.strip()))
    data = json.loads(proc.stdout)
    streams = data.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if video is None or audio is None:
        raise RuntimeError("Encoded video is missing a video or audio stream.")
    if video.get("codec_name") != "h264" or video.get("pix_fmt") != "yuv420p":
        raise RuntimeError("Unexpected video codec/pixel format: %r" % video)
    if (video.get("width"), video.get("height")) != (VIDEO_WIDTH, VIDEO_HEIGHT):
        raise RuntimeError("Unexpected video dimensions: %r" % video)
    if video.get("r_frame_rate") != "%d/1" % VIDEO_FPS:
        raise RuntimeError("Unexpected video frame rate: %r" % video.get("r_frame_rate"))
    if audio.get("codec_name") != "aac" or int(audio.get("sample_rate", 0)) != SAMPLE_RATE:
        raise RuntimeError("Unexpected audio stream: %r" % audio)
    if int(audio.get("channels", 0)) != 2:
        raise RuntimeError("Voice track must be AAC stereo.")
    duration = float(data["format"]["duration"])
    if duration > max_duration:
        raise RuntimeError("Encoded video is %.2f s, above the %.0f s hard cap." % (duration, max_duration))
    return {
        "duration": duration,
        "size": int(data["format"]["size"]),
        "video": video,
        "audio": audio,
    }


# ---------------------------------------------------------------------------
# Playwright screenshots
# ---------------------------------------------------------------------------


def launch_browser(playwright: Any) -> Any:
    last_error: Optional[Exception] = None
    for kwargs in ({"channel": "chrome"}, {}, {"channel": "chromium"}):
        try:
            return playwright.chromium.launch(
                headless=True,
                args=["--force-color-profile=srgb", "--font-render-hinting=none", "--hide-scrollbars"],
                **kwargs,
            )
        except Exception as exc:  # pragma: no cover - depends on local browsers
            last_error = exc
    raise RuntimeError(
        "No Chrome/Chromium browser available for scene screenshots. "
        "Install one with `pip install playwright && playwright install chromium` (or Google Chrome)."
    ) from last_error


def render_scene_frames(html_text: str, scene_count: int, work_dir: Path) -> List[Path]:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "Scene screenshots need Playwright. Install with `pip install playwright && playwright install chromium`."
        ) from exc

    work_dir.mkdir(parents=True, exist_ok=True)
    html_path = work_dir / "deck.html"
    html_path.write_text(html_text, encoding="utf-8")
    screenshots: List[Path] = []
    with sync_playwright() as playwright:
        browser = launch_browser(playwright)
        try:
            page = browser.new_page(
                viewport={"width": VIDEO_WIDTH, "height": VIDEO_HEIGHT},
                device_scale_factor=1,
            )
            page.goto(html_path.as_uri(), wait_until="load")
            page.evaluate("() => document.fonts.ready")
            page.wait_for_function("Array.from(document.images).every(i => i.complete && i.naturalWidth > 0)")
            for index in range(1, scene_count + 1):
                page.evaluate(
                    "(idx) => { document.querySelectorAll('.scene').forEach((el, j) => el.classList.toggle('active', j === idx)); }",
                    index - 1,
                )
                page.wait_for_timeout(150)
                target = work_dir / ("scene%d.png" % index)
                page.screenshot(path=str(target), full_page=False)
                if png_dimensions(target) != (VIDEO_WIDTH, VIDEO_HEIGHT):
                    raise RuntimeError("Scene %d screenshot is not %dx%d." % (index, VIDEO_WIDTH, VIDEO_HEIGHT))
                screenshots.append(target)
        finally:
            browser.close()
    return screenshots


# ---------------------------------------------------------------------------
# Optional hex transcribe check
# ---------------------------------------------------------------------------


def hex_available() -> bool:
    return shutil.which("hex") is not None


def hex_transcribe(video_path: Path, timeout: int = 900) -> str:
    proc = subprocess.run(
        ["hex", "transcribe", str(video_path)],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError("hex transcribe failed for %s: %s" % (video_path, proc.stderr.strip()[:300]))
    return proc.stdout.strip()


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def run_hex_check(
    video_path: Path,
    expected_terms: Sequence[str] = (),
    work_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Transcribe the final video with ``hex`` when available (non-fatal).

    Term matching ignores case, spaces and punctuation so ASR variants such as
    ``PR AUC``/``PRAUC`` or ``re essency``/``reessency`` count as matches.
    """
    if not hex_available():
        return {"available": False, "transcript": "", "matched": [], "missing": list(expected_terms)}
    try:
        transcript = hex_transcribe(video_path)
    except Exception as exc:  # pragma: no cover - depends on local hex install
        return {"available": True, "error": str(exc), "transcript": "", "matched": [], "missing": list(expected_terms)}
    if work_dir is not None:
        (work_dir / "transcript.txt").write_text(transcript + "\n", encoding="utf-8")
    squashed = _squash(transcript)
    matched = [term for term in expected_terms if _squash(term) in squashed]
    missing = [term for term in expected_terms if _squash(term) not in squashed]
    return {"available": True, "transcript": transcript, "matched": matched, "missing": missing}


_SCRIPT_ROW_RE = re.compile(r'^\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*"(.+?)"\s*\|\s*$', re.M)


def parse_script_scenes(script_path: Path) -> List[Dict[str, str]]:
    """Parse the quoted voice-over rows of a VIDEO_SCRIPT.md scene-plan table.

    Returns one dict per narrated scene: ``time``, ``visual`` and ``narration``.
    Generators use this so narration always matches the committed script.
    """
    text = Path(script_path).read_text(encoding="utf-8")
    rows = [
        {"time": time, "visual": visual, "narration": narration}
        for time, visual, narration in _SCRIPT_ROW_RE.findall(text)
    ]
    if not rows:
        raise RuntimeError("No narrated scene rows found in %s." % script_path)
    return rows


# ---------------------------------------------------------------------------
# Generic recording pipeline
# ---------------------------------------------------------------------------


def record_demo(
    *,
    out_path: Path,
    work_dir: Path,
    deck_html: str,
    scenes: Sequence[str],
    voice: str = tts_voice.DEFAULT_VOICE,
    speed: float = tts_voice.DEFAULT_SPEED,
    model_dir: Optional[Path] = None,
    max_duration: float = MAX_DURATION_SECONDS,
    hex_check: bool = True,
    expected_terms: Sequence[str] = (),
) -> Dict[str, Any]:
    """Render scenes, synthesize narration, encode and verify one demo video."""
    tts_voice.preflight_environment(voice)
    scene_frames = render_scene_frames(deck_html, len(scenes), work_dir)
    clip_paths = tts_voice.synthesize_scene_clips(scenes, work_dir, voice, speed, model_dir=model_dir)
    timeline_data, pcm = assemble_voice_track(
        clip_paths,
        expected_scenes=len(scenes),
        max_duration=max_duration,
        default_speed=tts_voice.DEFAULT_SPEED,
    )
    timeline_data["voice"] = voice
    timeline_data["speed"] = speed
    timeline_data["engine"] = "kokoro-onnx"
    (work_dir / "timeline.json").write_text(json.dumps(timeline_data, indent=2), encoding="utf-8")
    voice_wav = work_dir / "voice_track.wav"
    write_wav_mono48k(voice_wav, pcm)
    concat_path = work_dir / "concat.txt"
    write_concat_file(scene_frames, timeline_data["scene_durations"], concat_path)
    encode_video(concat_path, voice_wav, out_path, timeline_data["total_duration"])
    video_info = probe_video(out_path, max_duration=max_duration)
    hex_info = run_hex_check(out_path, expected_terms, work_dir) if hex_check else {"available": False}
    return {"out_path": out_path, "timeline": timeline_data, "video": video_info, "hex": hex_info}


def format_clock(seconds: float) -> str:
    minutes = int(seconds // 60)
    return "%d:%02d" % (minutes, int(round(seconds - minutes * 60)))


def _repo_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(Path(__file__).resolve().parents[1]).as_posix()
    except ValueError:
        return str(path)


def _print_hex_summary(hex_info: Dict[str, Any]) -> None:
    if hex_info.get("available") and hex_info.get("transcript"):
        print("  hex transcript: %d chars" % len(hex_info["transcript"]))
        if hex_info.get("matched") or hex_info.get("missing"):
            print(
                "  hex terms: %d matched, %d missing%s"
                % (
                    len(hex_info.get("matched") or []),
                    len(hex_info.get("missing") or []),
                    (" — " + ", ".join(hex_info.get("missing") or [])) if hex_info.get("missing") else "",
                )
            )
    elif hex_info.get("error"):
        print("  hex transcript check skipped: %s" % hex_info["error"])


def run_video_cli(
    *,
    door_label: str,
    description: str,
    default_out: Path,
    scene_labels: Sequence[str],
    record_fn: Callable[..., Dict[str, Any]],
    door_arguments: Callable[[argparse.ArgumentParser], None],
    door_kwargs: Callable[[argparse.Namespace], Dict[str, Any]],
    argv: Optional[Sequence[str]] = None,
) -> int:
    """Shared door CLI: parse arguments, call ``record_fn`` and print the summary."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--out", default=str(default_out), help="Output MP4 path (default: %s)." % _repo_relative(default_out)
    )
    door_arguments(parser)
    parser.add_argument("--voice", default=tts_voice.DEFAULT_VOICE, help="Kokoro voice name (default: af_heart).")
    parser.add_argument(
        "--speed",
        type=float,
        default=tts_voice.DEFAULT_SPEED,
        help="Kokoro speaking speed (default: 1.1; 1.0 is slower, higher is faster).",
    )
    parser.add_argument(
        "--model-dir",
        default=None,
        help="Directory for kokoro-v1.0.onnx and voices-v1.0.bin (default: ~/.cache/kokoro-onnx).",
    )
    parser.add_argument(
        "--work-dir",
        default=None,
        help="Keep deck.html, frames, voice clips, voice_track.wav, timeline.json and transcript.txt here.",
    )
    parser.add_argument("--no-hex-check", action="store_true", help="Skip the optional `hex transcribe` transcript check.")
    parser.add_argument(
        "--strict-hex",
        action="store_true",
        help="Fail with exit code 2 when `hex` is unavailable, errors, or misses an expected term.",
    )
    parser.add_argument("--quiet", action="store_true", help="Only print errors and the final summary.")
    args = parser.parse_args(argv)

    if not math.isfinite(args.speed) or args.speed <= 0:
        print("ERROR: --speed must be a positive number.", file=sys.stderr)
        return 2
    if args.strict_hex and args.no_hex_check:
        print("ERROR: --strict-hex cannot be combined with --no-hex-check.", file=sys.stderr)
        return 2

    temp_dir: Optional[tempfile.TemporaryDirectory[str]] = None
    try:
        if args.work_dir:
            work_dir = Path(args.work_dir)
            if work_dir.exists() and not work_dir.is_dir():
                raise RuntimeError("--work-dir %s exists and is not a directory." % work_dir)
            work_dir.mkdir(parents=True, exist_ok=True)
        else:
            temp_dir = tempfile.TemporaryDirectory(prefix=door_label.replace(" ", "").lower() + "-video-")
            work_dir = Path(temp_dir.name)

        result = record_fn(
            out_path=Path(args.out),
            work_dir=work_dir,
            voice=args.voice,
            speed=args.speed,
            model_dir=Path(args.model_dir) if args.model_dir else None,
            hex_check=not args.no_hex_check,
            **door_kwargs(args),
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
        print("%s demo video recorded: %s" % (door_label, out_path))
        print("  voice=%s speed=%.2f (kokoro-onnx)" % (args.voice, args.speed))
        print(
            "  scenes starts: "
            + ", ".join(
                "%s (%s)" % (format_clock(t), label) for t, label in zip(timeline["scene_starts"], scene_labels)
            )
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
    _print_hex_summary(hex_info)
    if args.strict_hex:
        if not hex_info.get("available"):
            print(
                "ERROR: --strict-hex requires the `hex` transcribe check, but it was unavailable.",
                file=sys.stderr,
            )
            return 2
        if hex_info.get("error"):
            print("ERROR: --strict-hex: %s" % hex_info["error"], file=sys.stderr)
            return 2
        missing = hex_info.get("missing") or []
        if missing:
            print(
                "ERROR: --strict-hex: transcript is missing expected term(s): %s" % ", ".join(missing),
                file=sys.stderr,
            )
            return 2
    return 0


# ---------------------------------------------------------------------------
# KC Terminal scene kit (shared CSS + HTML helpers)
# ---------------------------------------------------------------------------

BASE_CSS = r"""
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
  .pill.violet { border-color: rgba(167,139,250,.55); background: rgba(167,139,250,.08); color: #a78bfa; }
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
  .scene-title {
    position: relative; z-index: 2; display: flex; justify-content: space-between;
    align-items: flex-start; gap: 30px; margin-top: 24px;
  }
  .scene-title h2 { margin: 0; font-size: 52px; line-height: 1.04; letter-spacing: -0.035em; color: #eef8fb; font-weight: 800; }
  .scene-title .sub { margin-top: 10px; font-size: 21px; color: #8fa7b4; line-height: 1.3; }
  .scene-content { position: relative; z-index: 2; margin-top: 26px; }
  .metric-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; }
  .metric-row.three { grid-template-columns: repeat(3, 1fr); }
  .metric-row.five { grid-template-columns: repeat(5, 1fr); }
  .metric-card { padding: 20px 22px; border-top: 2px solid #00e5ff; border-radius: 0 0 6px 6px; }
  .metric-card .num { font-family: "SF Mono", Menlo, Monaco, Consolas, monospace; font-size: 44px; font-weight: 700; color: #eef8fb; letter-spacing: -0.03em; line-height: 1.05; }
  .metric-card .cap { margin-top: 9px; font-size: 16px; color: #8fa7b4; line-height: 1.3; }
  .metric-card.green { border-top-color: #00ffbb; }
  .metric-card.gold { border-top-color: #d4af37; }
  .metric-card.red { border-top-color: #ff5c8a; }
  .metric-card.violet { border-top-color: #a78bfa; }
  .cards-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; }
  .cards-grid.two { grid-template-columns: repeat(2, 1fr); }
  .info-card { padding: 24px 26px; min-height: 190px; border-left: 3px solid #16242e; }
  .info-card.cyan { border-left-color: #00e5ff; }
  .info-card.green { border-left-color: #00ffbb; }
  .info-card.gold { border-left-color: #d4af37; }
  .info-card.red { border-left-color: #ff5c8a; }
  .info-card.violet { border-left-color: #a78bfa; }
  .info-card .idx { font-family: "SF Mono", Menlo, Monaco, Consolas, monospace; font-size: 15px; letter-spacing: .14em; text-transform: uppercase; color: #7d98a6; font-weight: 700; }
  .info-card.cyan .idx { color: #00e5ff; }
  .info-card.green .idx { color: #00ffbb; }
  .info-card.gold .idx { color: #d4af37; }
  .info-card.red .idx { color: #ff5c8a; }
  .info-card.violet .idx { color: #a78bfa; }
  .info-card h3 { margin: 12px 0 8px; font-size: 28px; line-height: 1.15; color: #eef8fb; letter-spacing: -0.02em; }
  .info-card p { margin: 0; font-size: 19px; line-height: 1.42; color: #9db4c0; }
  .info-card ul { margin: 10px 0 0; padding-left: 22px; font-size: 18px; line-height: 1.5; color: #9db4c0; }
  .info-card li { margin-bottom: 6px; }
  .chart-grid { display: grid; grid-template-columns: 1.5fr 1fr; gap: 24px; align-items: start; }
  .chart-grid.single { grid-template-columns: 1fr; }
  .chart-img {
    display: block; width: 100%; height: auto; border: 1px solid #16242e; border-radius: 8px;
    box-shadow: 0 18px 50px rgba(0,0,0,.45);
  }
  .side { display: flex; flex-direction: column; gap: 14px; }
  .side-card { padding: 18px 22px; border-left: 3px solid #00e5ff; }
  .side-card.gold { border-left-color: #d4af37; }
  .side-card.green { border-left-color: #00ffbb; }
  .side-card.red { border-left-color: #ff5c8a; }
  .side-card.violet { border-left-color: #a78bfa; }
  .side-card .label { font-family: "SF Mono", Menlo, Monaco, Consolas, monospace; font-size: 14px; letter-spacing: .12em; text-transform: uppercase; color: #7d98a6; margin-bottom: 10px; }
  .side-card .main-metric { display: flex; justify-content: space-between; align-items: baseline; gap: 14px; margin: 6px 0; }
  .side-card .mname { font-size: 18px; color: #9db4c0; }
  .side-card .mval { font-family: "SF Mono", Menlo, Monaco, Consolas, monospace; font-size: 30px; font-weight: 700; color: #eef8fb; }
  .side-card .row { display: flex; justify-content: space-between; gap: 14px; font-size: 18px; padding: 5px 0; color: #9db4c0; }
  .side-card .row b { color: #eef8fb; font-family: "SF Mono", Menlo, Monaco, Consolas, monospace; font-size: 17px; }
  .side-card .delta { margin-top: 8px; font-size: 15px; color: #7d98a6; line-height: 1.35; }
  .side-card ul { margin: 4px 0 0; padding-left: 20px; font-size: 16px; line-height: 1.45; color: #9db4c0; }
  .side-card li { margin-bottom: 6px; }
  .metric-table { width: 100%; border-collapse: collapse; font-size: 19px; }
  .metric-table th {
    text-align: left; font-family: "SF Mono", Menlo, Monaco, Consolas, monospace; font-size: 14px;
    letter-spacing: .10em; text-transform: uppercase; color: #7d98a6; padding: 10px 14px;
    border-bottom: 1px solid #16242e; font-weight: 600;
  }
  .metric-table td { padding: 11px 14px; border-bottom: 1px solid #101d26; color: #b7cbd4; }
  .metric-table td.num { font-family: "SF Mono", Menlo, Monaco, Consolas, monospace; color: #eef8fb; }
  .metric-table tr.hi td { color: #eef8fb; font-weight: 600; }
  .hero { position: relative; z-index: 2; display: grid; grid-template-columns: 1.25fr .75fr; gap: 52px; margin-top: 72px; align-items: start; }
  .hero h1 { margin: 0; font-size: 92px; line-height: .98; letter-spacing: -0.045em; color: #eef8fb; font-weight: 800; }
  .hero h1 .accent { color: #00e5ff; }
  .hero .subtitle { margin-top: 26px; font-size: 30px; line-height: 1.3; color: #a9bfca; max-width: 1080px; }
  .hero .subtitle strong { color: #eef8fb; }
  .hero-kicker { display: flex; gap: 14px; align-items: center; margin-bottom: 26px; flex-wrap: wrap; }
  .hero-stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-top: 42px; max-width: 1110px; }
  .stat { padding: 20px 22px; border-top: 2px solid #00e5ff; background: rgba(10,18,24,.85); border-right: 1px solid #16242e; border-bottom: 1px solid #16242e; border-left: 1px solid #16242e; border-radius: 0 0 5px 5px; }
  .stat .value { font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 36px; font-weight: 700; color: #eef8fb; letter-spacing: -0.03em; }
  .stat .label { margin-top: 8px; font-size: 16px; color: #7d98a6; text-transform: uppercase; letter-spacing: .08em; }
  .hero-side { padding: 24px 26px; }
  .hero-side .head { font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 15px; letter-spacing: .14em; color: #7d98a6; text-transform: uppercase; border-bottom: 1px solid #16242e; padding-bottom: 14px; margin-bottom: 16px; }
  .hero-side .row { display: flex; justify-content: space-between; gap: 16px; font-size: 20px; padding: 8px 0; color: #b7cbd4; }
  .hero-side .row b { color: #eef8fb; font-family: "SF Mono", Menlo, Consolas, monospace; }
  .closing { margin-top: 24px; padding: 22px 26px; display: flex; justify-content: space-between; align-items: center; gap: 24px; }
  .closing .url { font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 28px; color: #eef8fb; letter-spacing: -0.02em; }
  .closing .meta { margin-top: 8px; font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 16px; color: #7d98a6; }
  .note { margin-top: 18px; padding: 14px 20px; font-size: 17px; color: #8fa7b4; line-height: 1.4; }
  .note strong { color: #eef8fb; }
"""


def esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def pill(text: str, variant: str = "") -> str:
    cls = "pill" + (" " + variant if variant else "")
    return '<span class="%s">%s</span>' % (cls, text)


def footer(index: int, total: int, center: str, live_text: str = DEFAULT_FOOTER_LIVE) -> str:
    bars = "".join('<span class="bar%s"></span>' % (" on" if i <= index else "") for i in range(1, total + 1))
    return (
        '<div class="footer"><span><span class="live">%s</span></span>'
        '<span class="mono">%s</span>'
        '<span class="progress"><span>%02d / %02d</span>%s</span></div>'
        % (live_text, center, index, total, bars)
    )


def scene_section(
    index: int,
    total: int,
    *,
    right: str,
    heading: str,
    subheading: str,
    body_html: str,
    pill_html: str = "",
    footer_center: str = "",
    live_text: str = DEFAULT_FOOTER_LIVE,
    show_title: bool = True,
    extra_top_html: str = "",
) -> str:
    title_html = ""
    if show_title:
        title_html = (
            '<div class="scene-title"><div><h2>%s</h2><div class="sub">%s</div></div>%s</div>'
            % (heading, subheading, pill_html)
        )
    return (
        '<section class="scene" id="s%d"><div class="grid"></div>%s<div class="topbar">'
        '<span><span class="brand">KRUPP CAPITAL</span> · ADVENT OF TABPFN-4 2026</span>'
        '<span class="right">%s</span></div>%s<div class="scene-content">%s</div>%s</section>'
        % (index, extra_top_html, right, title_html, body_html, footer(index, total, footer_center, live_text))
    )


def deck_html(title: str, sections: Sequence[str], *, css_extra: str = "") -> str:
    return (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<title>%s</title>\n'
        "<style>%s%s</style>\n</head>\n<body>\n%s\n</body>\n</html>\n"
        % (esc(title), BASE_CSS, css_extra, "\n".join(sections))
    )


def data_uri_png(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError("Missing chart image: %s" % path)
    return "data:image/png;base64,%s" % base64.b64encode(path.read_bytes()).decode("ascii")


def metric_cards(items: Sequence[Tuple[str, str]], *, variant: str = "", count_class: str = "") -> str:
    cards = "".join(
        '<div class="metric-card card%s%s"><div class="num">%s</div><div class="cap">%s</div></div>'
        % (" " + variant if variant else "", "", value, caption)
        for value, caption in items
    )
    return '<div class="metric-row%s">%s</div>' % ((" " + count_class) if count_class else "", cards)


def info_cards(items: Sequence[Tuple[str, str, str]], *, columns: str = "three", accents: Sequence[str] = ()) -> str:
    cards: List[str] = []
    for idx, (kicker, heading, body) in enumerate(items):
        accent = accents[idx] if idx < len(accents) else ""
        cards.append(
            '<div class="info-card card%s"><div class="idx">%s</div><h3>%s</h3><p>%s</p></div>'
            % ((" " + accent) if accent else "", kicker, heading, body)
        )
    grid_class = "cards-grid" + (" two" if columns == "two" else "")
    return '<div class="%s">%s</div>' % (grid_class, "".join(cards))


def closing_block(meta_text: str, *, status_html: str = "") -> str:
    status = status_html or ('<span class="pill green">%s</span>' % SECURITY_PILL)
    return (
        '<div class="closing card"><div><div class="url">%s</div><div class="meta">%s</div></div>'
        '<div style="text-align:right">%s</div></div>' % (REPO_URL, meta_text, status)
    )


