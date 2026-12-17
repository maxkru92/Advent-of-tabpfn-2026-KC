"""Pytest configuration for Door 03b tests."""
from __future__ import annotations

import sys
from pathlib import Path

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(DOOR_DIR / "src") not in sys.path:
    sys.path.insert(0, str(DOOR_DIR / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
