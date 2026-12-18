#!/usr/bin/env python3
"""Reusable local neural voice-over synthesis for the demo videos.

Turns narration scenes into 48 kHz mono 16-bit WAV clips with the local
Kokoro-82M model (``kokoro-onnx``, on-device ONNX inference). Every door's
``src/record_demo_video.py`` uses it through :mod:`shared.demo_video`, so every
video shares one voice standard.

Defaults: voice ``af_heart`` (US English, female), speed 1.1 (natural narration
pace, about 105-110 words per minute), sentence pause 0.35 s, clause pause
0.12 s. Use speed 1.0 for slower or 1.2 for slightly faster speech.

The Kokoro model files (``kokoro-v1.0.onnx`` + ``voices-v1.0.bin``, about
350 MB) are downloaded once into ``~/.cache/kokoro-onnx`` (or ``model_dir`` /
``$KOKORO_CACHE_DIR``) and verified by exact size and SHA-256. No API calls or
credentials are needed.

Requirements: ``kokoro-onnx`` (``pip install kokoro-onnx``), ``numpy``, and
``ffmpeg``/``ffprobe`` on PATH for duration probing and encoding.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import re
import shutil
import urllib.request
import wave
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

DEFAULT_VOICE = "af_heart"
DEFAULT_SPEED = 1.1
OUTPUT_SAMPLE_RATE = 48000
KOKORO_SAMPLE_RATE = 24000
SENTENCE_PAUSE = 0.35
CLAUSE_PAUSE = 0.12
LANG = "en-us"

KOKORO_MODEL_NAME = "kokoro-v1.0.onnx"
KOKORO_VOICES_NAME = "voices-v1.0.bin"
_KOKORO_BASE_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
KOKORO_MODEL_URL = _KOKORO_BASE_URL + KOKORO_MODEL_NAME
KOKORO_VOICES_URL = _KOKORO_BASE_URL + KOKORO_VOICES_NAME
KOKORO_MODEL_SIZE = 325532387
KOKORO_VOICES_SIZE = 28214398
KOKORO_MODEL_SHA256 = "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5"
KOKORO_VOICES_SHA256 = "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d"


# Narration spelling fixes so Kokoro pronounces technical terms clearly. Replaced
# before synthesis only; the written script and on-screen text stay unchanged.
PRONUNCIATION_RULES = (
    (re.compile(r"\bTabPFN-4\s+v4_default\b"), "Tab P F N four, vee four default"),
    (re.compile(r"\bTabPFN-4\b"), "Tab P F N four"),
    (re.compile(r"\bTabPFN-Rel\b"), "Tab P F N Rell"),
    (re.compile(r"\bTabPFN\b"), "Tab P F N"),
    (re.compile(r"\bPR-AUC\b"), "P R A U C"),
    (re.compile(r"\bROC-AUC\b"), "R O C A U C"),
    (re.compile(r"\bHistGradientBoosting\b"), "Hist Gradient Boosting"),
    (re.compile(r"\bHistGB\b"), "Hist G B"),
    (re.compile(r"\bLightGBM\b"), "Light G B M"),
    (re.compile(r"\bIV/RV\b"), "I V over R V"),
    (re.compile(r"\bIV\b"), "I V"),
    (re.compile(r"\bRV\b"), "R V"),
    (re.compile(r"\bP_win\b"), "P win"),
    (re.compile(r"\bv4_default\b"), "vee four default"),
    (re.compile(r"\bus10y\b", re.IGNORECASE), "U S ten-year"),
    (re.compile(r"\b([Gg])itignored\b"), lambda m: ("G" if m.group(1) == "G" else "g") + "it ignored"),
    (re.compile(r"\benv file\b", re.IGNORECASE), "E N V file"),
    (re.compile(r"\baccel-neg\b", re.IGNORECASE), "negative acceleration"),
    (re.compile(r"\bbar-keyed\b", re.IGNORECASE), "bar keyed"),
    (re.compile(r"\bNaN-drift\b"), "nan drift"),
    (re.compile(r"\bNaN\b"), "nan"),
    (re.compile(r"\b([Pp])reflight\b"), lambda m: ("P" if m.group(1) == "P" else "p") + "re-flight"),
    (re.compile(r"\b([Dd])oor[\s_-]*15\b"), lambda m: ("D" if m.group(1) == "D" else "d") + "oor fifteen"),
    (re.compile(r"(\d+(?:\.\d+)?)\s+ms\b"), r"\1 milliseconds"),
    (re.compile(r"(\d+(?:\.\d+)?)\s+s\b"), r"\1 seconds"),
    (re.compile(r"(\d+(?:\.\d+)?)\s+Hz\b"), r"\1 hertz"),
    (re.compile(r"\bBrier\b"), "Bryer"),
    (re.compile(r"\b([Rr])ecency\b"), lambda m: "Reesency" if m.group(1) == "R" else "reesency"),
)


def normalize_narration(text: str) -> str:
    """Apply pronunciation spelling fixes to narration text before TTS synthesis."""
    text = text.replace("`", "")
    for pattern, replacement in PRONUNCIATION_RULES:
        text = pattern.sub(replacement, text)
    return text


def default_model_dir() -> Path:
    """Directory used for the downloaded Kokoro model files."""
    return Path(os.environ.get("KOKORO_CACHE_DIR", str(Path.home() / ".cache" / "kokoro-onnx")))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_ok(path: Path, expected_size: int, expected_sha256: str) -> bool:
    return path.is_file() and path.stat().st_size == expected_size and _sha256(path) == expected_sha256


def _download_file(url: str, target: Path, expected_size: int, expected_sha256: str) -> None:
    """Download a model file atomically and verify its size and SHA-256."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as handle:
            shutil.copyfileobj(response, handle, length=1024 * 1024)
        size = tmp.stat().st_size
        if size != expected_size:
            raise RuntimeError(
                "Downloaded %s has %d bytes (expected %d)." % (target.name, size, expected_size)
            )
        digest = _sha256(tmp)
        if digest != expected_sha256:
            raise RuntimeError(
                "Downloaded %s failed SHA-256 verification (got %s)." % (target.name, digest)
            )
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def ensure_model(model_dir: Optional[Path] = None) -> Tuple[Path, Path]:
    """Return verified (model, voices) paths, downloading them once if needed."""
    directory = Path(model_dir) if model_dir is not None else default_model_dir()
    files = (
        (directory / KOKORO_MODEL_NAME, KOKORO_MODEL_URL, KOKORO_MODEL_SIZE, KOKORO_MODEL_SHA256),
        (directory / KOKORO_VOICES_NAME, KOKORO_VOICES_URL, KOKORO_VOICES_SIZE, KOKORO_VOICES_SHA256),
    )
    for path, url, size, sha256 in files:
        if not _file_ok(path, size, sha256):
            try:
                _download_file(url, path, size, sha256)
            except Exception as exc:
                raise RuntimeError(
                    "Kokoro model file %s is missing or corrupt and could not be downloaded: %s"
                    % (path, exc)
                ) from exc
    return directory / KOKORO_MODEL_NAME, directory / KOKORO_VOICES_NAME


def preflight_environment(voice: str = DEFAULT_VOICE) -> None:
    """Check external tools and the kokoro-onnx package before synthesis."""
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise RuntimeError("`%s` is required on PATH." % tool)
    if importlib.util.find_spec("kokoro_onnx") is None:
        raise RuntimeError(
            "Voice-over synthesis needs the local neural TTS package `kokoro-onnx` "
            "(voice %s). Install it with `pip install kokoro-onnx`." % voice
        )


def write_wav_mono48k(path: Path, pcm: bytes) -> None:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(OUTPUT_SAMPLE_RATE)
        handle.writeframes(pcm)


def resample_to_48k(samples: Any, source_rate: int) -> Any:
    """Linearly resample mono float samples from source_rate to 48 kHz."""
    import numpy as np

    if source_rate == OUTPUT_SAMPLE_RATE:
        return samples
    count = int(round(len(samples) * OUTPUT_SAMPLE_RATE / float(source_rate)))
    if count <= 0:
        return samples
    positions = np.arange(count, dtype=np.float64) * (float(source_rate) / OUTPUT_SAMPLE_RATE)
    return np.interp(positions, np.arange(len(samples), dtype=np.float64), samples).astype(np.float32)


def float_to_pcm16(samples: Any) -> bytes:
    """Convert mono float samples in [-1, 1] to little-endian 16-bit PCM bytes."""
    import numpy as np

    clipped = np.clip(samples, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def synthesize_scene_clips(
    scenes: Sequence[str],
    out_dir: Path,
    voice: str = DEFAULT_VOICE,
    speed: float = DEFAULT_SPEED,
    model_dir: Optional[Path] = None,
) -> List[Path]:
    """Synthesize one 48 kHz mono WAV per scene with the local Kokoro neural voice."""
    preflight_environment(voice)
    if speed <= 0:
        raise ValueError("Voice speed must be positive.")
    from kokoro_onnx import Kokoro

    model_path, voices_path = ensure_model(model_dir)
    try:
        kokoro = Kokoro(str(model_path), str(voices_path))
    except Exception as exc:
        raise RuntimeError(
            "Could not load the Kokoro model from %s: %s" % (model_path.parent, exc)
        ) from exc
    available = kokoro.get_voices()
    if voice not in available:
        raise RuntimeError(
            "Unknown Kokoro voice %r. Available voices: %s" % (voice, ", ".join(sorted(available)))
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    clips: List[Path] = []
    for index, text in enumerate(scenes, start=1):
        samples, sample_rate = kokoro.create(
            normalize_narration(text),
            voice=voice,
            speed=float(speed),
            lang=LANG,
            sentence_pause=SENTENCE_PAUSE,
            clause_pause=CLAUSE_PAUSE,
        )
        if int(sample_rate) != KOKORO_SAMPLE_RATE:
            raise RuntimeError(
                "Unexpected Kokoro sample rate %r (expected %d)." % (sample_rate, KOKORO_SAMPLE_RATE)
            )
        pcm = float_to_pcm16(resample_to_48k(samples, int(sample_rate)))
        if not pcm:
            raise RuntimeError("Kokoro produced no audio for scene %d." % index)
        wav = out_dir / ("scene%d.wav" % index)
        write_wav_mono48k(wav, pcm)
        clips.append(wav)
    return clips
