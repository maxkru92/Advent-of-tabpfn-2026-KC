"""Pytest path setup for Door 15 tests (works from repo root and door folder)."""
from __future__ import annotations

import sys
from pathlib import Path

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent
for _path in (str(DOOR_DIR / "src"), str(DOOR_DIR), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)
