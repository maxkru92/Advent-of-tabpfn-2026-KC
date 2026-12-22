#!/usr/bin/env python3
"""Declare the live-fit scope for the post-reset run.

Modes
-----
full
    Full planned live scope (all 11 fits). Use only if Prior Labs raises the
    daily token limit enough for the remaining plan (11,738,433 credits).
option2_drop_btc500k
    Old Option 2 scope (not used for the corrected Path B'): runs BTCUSDT v4
    1M, BTCUSDT v3.5 1M and ETHUSDT v4 100k; skips BTC v4 500k, ETH v4 1M
    and ETH v4 full. Kept for reference only.
path_b_prime
    Corrected Path B' (daily limit stays 5,000,000): run ETHUSDT v4 full
    (2,984,826), ETHUSDT v4 100k (227,410) and BTCUSDT v3.5 1M (1,492,413)
    = 4,704,649 credits. BTCUSDT v4 500k, BTCUSDT v4 1M and ETHUSDT v4 1M
    are declared baselines-only. BTC v4 1M is skipped because the cached
    BTC v4 full fit already covers the top context on BTC.

Writes ``results/live_scope.json``. The assembler excludes skipped keys from
the expected live set and marks them **BASELINES ONLY** in README and charts.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent
for _path in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import config  # noqa: E402

SCOPE_PATH = config.RESULTS_DIR / "live_scope.json"
MODES = ("full", "option2_drop_btc500k", "path_b_prime")
OPTION2_SKIPPED = [
    "BTCUSDT|v4|500k",
    "ETHUSDT|v4|1M",
    "ETHUSDT|v4|full",
]
PATH_B_PRIME_SKIPPED = [
    "BTCUSDT|v4|500k",
    "BTCUSDT|v4|1M",
    "ETHUSDT|v4|1M",
]
DEFAULT_REASONS = {
    "full": "Full planned live scope: BTCUSDT v4 ladder (10k..full), BTCUSDT v3.5 1M, ETHUSDT v4 reduced ladder (100k, 1M, full).",
    "option2_drop_btc500k": (
        "Daily token limit 5,000,000 (resets 00:00 UTC) cannot fund the full remaining plan before the deadline; "
        "declared baselines-only: BTCUSDT v4 500k, ETHUSDT v4 1M and ETHUSDT v4 full. Live fits run: BTCUSDT v4 1M, "
        "BTCUSDT v3.5 1M, ETHUSDT v4 100k."
    ),
    "path_b_prime": (
        "Corrected Path B': daily token limit stays 5,000,000 (no Prior Labs increase before the UTC reset), "
        "so one 5M day fits only 4,704,649 credits of remaining quotes. Live fits run: ETHUSDT v4 full "
        "(2,984,826), ETHUSDT v4 100k (227,410) and BTCUSDT v3.5 1M (1,492,413). Declared baselines-only: "
        "BTCUSDT v4 500k, BTCUSDT v4 1M (duplicates the cached BTC v4 full top context) and ETHUSDT v4 1M."
    ),
}


def write_scope(mode: str, reason: Optional[str] = None) -> Dict[str, Any]:
    if mode not in MODES:
        raise SystemExit("unknown mode %r (choose from %s)" % (mode, ", ".join(MODES)))
    payload: Dict[str, Any] = {
        "mode": mode,
        "skipped_keys": (
            []
            if mode == "full"
            else (list(PATH_B_PRIME_SKIPPED) if mode == "path_b_prime" else list(OPTION2_SKIPPED))
        ),
        "reason": reason or DEFAULT_REASONS[mode],
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    SCOPE_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Write results/live_scope.json for the Door 01 live run.")
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--reason", default=None)
    args = parser.parse_args(argv)
    payload = write_scope(args.mode, args.reason)
    print("[door01] live scope: %s (skipped: %s)" % (payload["mode"], ", ".join(payload["skipped_keys"]) or "none"))
    print("[door01] wrote %s" % SCOPE_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
