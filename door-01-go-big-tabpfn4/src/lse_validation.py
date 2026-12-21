#!/usr/bin/env python3
"""OPTIONAL LSE validation arm — licence-guarded, code-only.

LSE Terms/Data Licence (verified 2026-12-21): personal research/model
training allowed; sharing charts and aggregate results allowed;
distributing data in any form (explicitly CSV/Parquet) forbidden;
open-source projects ship code that fetches with the reader's own key,
never a copy of the data.

Guardrails enforced here:
- Fetch only with the user's own LSE_API_KEY from the environment.
- Raw LSE rows/features/predictions are written ONLY under data/lse/
  (gitignored) and must never be committed or published.
- Only aggregate metrics (results/lse_aggregate_metrics.json) may leave
  this machine, with licence disclosure.
Binance remains the primary public brief dataset; this arm is optional
stage 2 after the Binance ladder, with its own credit cap.
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path

LICENCE_NOTE = ("LSE validation arm: data fetched with the reader's own "
                "LSE_API_KEY under LSE personal-use licence; no LSE rows, "
                "features or predictions are distributed — aggregate "
                "metrics only.")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="SPY", choices=["ES", "SPY"])
    ap.add_argument("--credit-cap", type=float, default=500_000)
    ap.add_argument("--dry-run", action="store_true", help="print plan, fetch nothing")
    a = ap.parse_args()
    print(LICENCE_NOTE)
    print(f"plan: fetch {a.symbol} 1m via own LSE_API_KEY -> data/lse/ (gitignored), "
          f"same 24-feature/next-15m protocol where fields allow (taker fields "
          f"absent on LSE -> documented feature subset), TabPFN ladder subset "
          f"100k/500k/full, separate credit cap {a.credit_cap:.0f}, "
          f"aggregate metrics -> results/lse_aggregate_metrics.json")
    if a.dry_run:
        return
    if not os.environ.get("LSE_API_KEY"):
        sys.exit("LSE_API_KEY not set — fetch with your own key only; nothing downloaded.")
    sys.exit("LSE fetch intentionally not wired in this module: implement against "
             "the LSE connector docs on the coding-agent machine, keeping all "
             "outputs under data/lse/ and publishing aggregates only.")

if __name__ == "__main__":
    main()

RTH_LABEL_RULE = """
LSE RTH protocol (ES/SPY): regular session only; drop the last 15 bars of
each session; discard any label whose t+15 horizon crosses the session
boundary (overnight/weekend/holiday); half-days use the exchange calendar
close; DST transitions follow exchange local time (America/New_York),
timestamps stored UTC; sessions with <60 bars are dropped and counted.
LSE results are never pooled with Binance; separate section, aggregate
metrics only, credit line: Data: London Strategic Edge.
"""
