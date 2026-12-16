#!/usr/bin/env python3
"""Interactive CLI for the Door 10 Predictive Quant Agent.

Run from the door folder:
    python3 -m src.demo_cli --demo --offline-demo
    python3 -m src.demo_cli --query "What was the maximum VIX level in the door15 test split?"
    python3 -m src.demo_cli --demo --live

The demo executes four representative queries (1 LOOKUP, 2 PREDICTION,
1 AMBIGUOUS) end-to-end with a routing trace and writes a deterministic
transcript to results/demo_transcript.json only when every query succeeds
(a failed --live run never overwrites the committed offline transcript).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent
if str(DOOR_DIR) not in sys.path:
    sys.path.insert(0, str(DOOR_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent import DEMO_QUERIES, answer_query, route_query  # noqa: E402
from src.tabpfn_tool import LiveBackendUnavailable, SEED, build_tabpfn_tool  # noqa: E402

ENGINE_META = {
    "offline-demo": {"engine": "tabpfn4_offline_surrogate", "display_name": "TabPFN-4 · offline demo"},
    "live": {"engine": "tabpfn4_live", "display_name": "TabPFN-4 · live"},
}


def _make_tool_factory(mode: str) -> Any:
    cache: Dict[str, Any] = {}

    def factory() -> Any:
        if "tool" not in cache:
            cache["tool"] = build_tabpfn_tool(mode=mode, horizon="0dte")
        return cache["tool"]

    return factory


def run_demo(mode: str) -> Dict[str, Any]:
    factory = _make_tool_factory(mode)
    query_results = [answer_query(query, tool_factory=factory) for query in DEMO_QUERIES]
    intents: Dict[str, int] = {"LOOKUP": 0, "PREDICTION": 0, "AMBIGUOUS": 0}
    for item in query_results:
        intent = item["routing"]["intent"]
        intents[intent] = intents.get(intent, 0) + 1
    all_ok = all(
        isinstance(item.get("answer"), dict)
        and (bool(item["answer"].get("ok")) or item["answer"].get("type") == "clarification")
        for item in query_results
    )
    transcript: Dict[str, Any] = {
        "mode": mode,
        "execution_mode": "offline_demo" if mode == "offline-demo" else "live",
        "engine": ENGINE_META[mode]["engine"],
        "display_name": ENGINE_META[mode]["display_name"],
        "live_tabpfn_used": bool(mode == "live"),
        "seed": SEED,
        "queries": query_results,
        "summary": {
            "total": len(query_results),
            "intents": intents,
            "all_ok": bool(all_ok),
            "demo_queries": list(DEMO_QUERIES),
        },
    }
    return transcript


def _print_result(item: Dict[str, Any]) -> None:
    routing = item["routing"]
    print("QUERY: %s" % item["query"])
    print("ROUTE: %s (confidence=%.2f) — %s" % (routing["intent"], routing["confidence"], routing["reason"]))
    for step in item["trace"]:
        print("  trace: %s" % step)
    answer = item.get("answer") or {}
    if answer.get("type") == "lookup":
        print("ANSWER: %s=%s on %s %s split (%s rows, exact pandas aggregation)" % (
            answer["metric"], answer["value"], answer["dataset"], answer["split"], answer["rows"]
        ))
    elif answer.get("type") == "prediction":
        print(
            "ANSWER: %d/%d 0DTE windows above P>=%.2f; top window=%s P=%.3f (90%% CI %.3f–%.3f); mode=%s"
            % (
                answer["n_windows_above_threshold"],
                answer["n_windows"],
                answer["action_threshold"],
                answer["top_contexts"][0]["label"],
                answer["top_contexts"][0]["probability"],
                answer["top_contexts"][0]["ci_low"],
                answer["top_contexts"][0]["ci_high"],
                answer["mode"],
            )
        )
        expl = answer.get("explanation", {})
        print("EXPLAIN: %s" % expl.get("rationale", ""))
    elif answer.get("type") == "clarification":
        print("CLARIFY: %s" % answer["question"])
        print("SCHEMA: %d concrete suggestions attached" % len(answer.get("schema_suggestions", [])))
    else:
        print("ANSWER ERROR: %s — %s" % (answer.get("error"), answer.get("message", answer.get("errors", ""))))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Door 10 Predictive Quant Agent CLI (offline-demo or live).")
    parser.add_argument("--demo", action="store_true", help="Run the four representative demo queries with routing trace.")
    parser.add_argument("--query", default=None, help="Run one natural-language query.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--offline-demo", action="store_true", help="Deterministic offline surrogate (default).")
    mode_group.add_argument("--live", action="store_true", help="Use a real TabPFN-4 backend (tabpfn / tabpfn_client + TABPFN_API_KEY).")
    parser.add_argument("--out", default=None, help="Transcript path for --demo (default: results/demo_transcript.json).")
    args = parser.parse_args(argv)
    mode = "live" if args.live else "offline-demo"

    if not args.demo and not args.query:
        parser.error("pass --demo or --query")

    if args.demo:
        transcript = run_demo(mode)
        for index, item in enumerate(transcript["queries"], start=1):
            print("=== Demo query %d/%d ===" % (index, transcript["summary"]["total"]))
            _print_result(item)
        if not transcript["summary"]["all_ok"]:
            print(
                "[door10] ERROR: one or more demo queries failed (mode=%s); transcript not written" % mode,
                file=sys.stderr,
            )
            return 2
        out_path = Path(args.out) if args.out else (DOOR_DIR / "results" / "demo_transcript.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_name(out_path.name + ".tmp")
        tmp_path.write_text(json.dumps(transcript, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(tmp_path, out_path)
        print("[door10] transcript written: %s" % out_path)
        return 0

    decision = route_query(args.query)
    tool_factory = _make_tool_factory(mode) if decision.intent == "PREDICTION" else None
    result = answer_query(args.query, tool_factory=tool_factory)
    _print_result(result)
    answer = result.get("answer") or {}
    if answer.get("error") == "live_backend_unavailable":
        print("[door10] ERROR: %s" % answer.get("message", ""), file=sys.stderr)
        return 2
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0 if (answer.get("ok") or answer.get("type") == "clarification") else 1


if __name__ == "__main__":
    sys.exit(main())
