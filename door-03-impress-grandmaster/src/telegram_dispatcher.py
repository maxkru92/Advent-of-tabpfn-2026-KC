#!/usr/bin/env python3
"""Door 03 — auditable Institutional Pre-Market Briefing dispatcher.

Default mode is ``--dry-run``: it prints a deterministic briefing with the
champion model's regime probability, top feature drivers and a SHA-256 audit
hash of the canonical JSON payload. It never touches the network and never
reads tokens.

Live dispatch requires BOTH ``--send`` AND the ``TELEGRAM_BOT_TOKEN`` and
``TELEGRAM_CHAT_ID`` environment variables (never committed to the repo).
The token is read only from the environment and is never printed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

DOOR_DIR = Path(__file__).resolve().parents[1]
DEFAULT_METRICS = DOOR_DIR / "results" / "metrics.json"


def load_metrics(metrics_path: Path = DEFAULT_METRICS) -> Dict[str, Any]:
    return json.loads(Path(metrics_path).read_text(encoding="utf-8"))


def _fmt_prob(value: Any) -> str:
    if value is None:
        return "n/a"
    return "%.4f" % float(value)


def _fmt_value(value: Any) -> str:
    if value is None:
        return "n/a"
    number = float(value)
    magnitude = abs(number)
    if magnitude >= 1000:
        return "%.1f" % number
    if magnitude >= 1:
        return "%.4f" % number
    return "%.6f" % number


def build_briefing_payload(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Build the canonical briefing payload with a deterministic SHA-256 hash."""
    meta = metrics["meta"]
    signal = metrics["latest_signal"]
    champion_test = metrics["champion_test"]
    rows = metrics["data_gate"]["door15"]["rows"]
    payload: Dict[str, Any] = {
        "briefing_version": "1.0",
        "institution": "Krupp Capital",
        "door": "Door 03 — Impress the Grandmaster",
        "track": 'Track B "In the Wild"',
        "execution_mode": meta["execution_mode"],
        "live_tabpfn_used": bool(meta["live_tabpfn_used"]),
        "engine_note": meta.get("offline_demo_note", ""),
        "as_of_utc": signal["as_of_utc"],
        "symbol": signal["symbol"],
        "champion_round": metrics["champion_round"],
        "champion_label": metrics["champion_label"],
        "regime_probability": signal["regime_probability"],
        "decision_threshold": signal["decision_threshold"],
        "regime_label": signal["regime_label"],
        "top_feature_drivers": signal["drivers"],
        "model_snapshot": {
            "test_roc_auc": champion_test["roc_auc"],
            "test_pr_auc": champion_test["pr_auc"],
            "test_brier": champion_test["brier"],
            "test_brier_skill_score": champion_test["brier_skill_score"],
            "test_log_loss": champion_test["log_loss"],
            "test_ece": champion_test["ece"],
        },
        "provenance": {
            "source": signal["source"],
            "rows": rows,
            "split": "official chronological 70/15/15 (train/validation/test)",
        },
        "disclaimer": meta.get("disclaimer", "Research output; not investment advice."),
    }
    payload["audit_sha256"] = compute_audit_sha256(payload)
    return payload


def compute_audit_sha256(payload: Dict[str, Any]) -> str:
    """SHA-256 over the canonical JSON (sorted keys, compact separators)."""
    body = {key: value for key, value in payload.items() if key != "audit_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def render_briefing_text(payload: Dict[str, Any], dry_run: bool = True) -> str:
    """Deterministic plain-text briefing with an explicit dry-run marker."""
    marker = "[DRY-RUN]" if dry_run else "[SEND]"
    snapshot = payload["model_snapshot"]
    provenance = payload["provenance"]
    lines = [
        "%s KRUPP CAPITAL · INSTITUTIONAL PRE-MARKET BRIEFING" % marker,
        "%s · %s" % (payload["door"], payload["track"]),
        "=" * 64,
        "As of (UTC): %s | Symbol: %s" % (payload["as_of_utc"], payload["symbol"]),
        "Execution mode: %s | Live TabPFN-4 used: %s"
        % (payload["execution_mode"], "yes" if payload["live_tabpfn_used"] else "no"),
        "Champion: %s" % payload["champion_label"],
        "",
        "VOLATILITY-EXPANSION REGIME SIGNAL",
        "  Probability (next-4h RV expansion): %s" % _fmt_prob(payload["regime_probability"]),
        "  Decision threshold (validation F1-max): %s" % _fmt_prob(payload["decision_threshold"]),
        "  Regime call: %s" % payload["regime_label"],
        "",
        "TOP FEATURE DRIVERS (validation Spearman rho, |rho| descending)",
    ]
    for index, driver in enumerate(payload["top_feature_drivers"], start=1):
        lines.append(
            "  %d. %-18s rho=%+.4f  latest=%s"
            % (
                index,
                driver["feature"],
                float(driver["spearman_rho"]),
                _fmt_value(driver.get("latest_value")),
            )
        )
    lines.extend(
        [
            "",
            "MODEL SNAPSHOT (official test split, champion round)",
            "  ROC-AUC %.4f | PR-AUC %.4f | Brier %.4f | BSS %+.4f | Log-Loss %.4f | ECE %.4f"
            % (
                snapshot["test_roc_auc"],
                snapshot["test_pr_auc"],
                snapshot["test_brier"],
                snapshot["test_brier_skill_score"],
                snapshot["test_log_loss"],
                snapshot["test_ece"],
            ),
            "Provenance: %s · %s rows · %s" % (provenance["source"], format(provenance["rows"], ","), provenance["split"]),
            "Engine note: %s" % payload["engine_note"],
            "Disclaimer: %s" % payload["disclaimer"],
            "-" * 64,
            "Audit SHA-256: %s" % payload["audit_sha256"],
        ]
    )
    if dry_run:
        lines.append(
            "[DRY-RUN] No network call was made and no message was dispatched. "
            "Use --send with environment-configured bot credentials to dispatch."
        )
    return "\n".join(lines)


def dispatch_telegram(text: str, timeout: float = 10.0) -> Dict[str, Any]:
    """Send the briefing via Telegram Bot API (requires explicit --send and env vars)."""
    bot_token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not bot_token or not chat_id:
        raise RuntimeError(
            "--send requires TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID to be set in the environment; "
            "nothing was sent. Use --dry-run for the offline briefing."
        )
    url = "https://api.telegram.org/bot%s/sendMessage" % bot_token
    body = json.dumps({"chat_id": chat_id, "text": text, "disable_web_page_preview": True}).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:  # nosec - explicit --send only
        status = getattr(response, "status", 200)
        raw = response.read().decode("utf-8", errors="replace")
    try:
        parsed = json.loads(raw)
    except Exception:
        parsed = {"ok": False}
    return {"http_status": int(status), "ok": bool(parsed.get("ok", False))}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Door 03 pre-market briefing dispatcher (deterministic dry-run by default)."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Print the briefing only (default, no network).")
    mode.add_argument("--send", action="store_true", help="Dispatch live via Telegram Bot API (needs env credentials).")
    parser.add_argument("--json", action="store_true", help="Print the canonical JSON payload instead of text.")
    parser.add_argument("--metrics", default=str(DEFAULT_METRICS), help="Path to results/metrics.json.")
    parser.add_argument("--out", default=None, help="Optional path to write the dry-run briefing text.")
    args = parser.parse_args(argv)

    dry_run = not args.send
    try:
        metrics = load_metrics(Path(args.metrics))
    except Exception as exc:
        print("[telegram_dispatcher] ERROR: cannot read metrics JSON: %s" % exc, file=sys.stderr)
        return 2
    payload = build_briefing_payload(metrics)
    if args.json:
        output = json.dumps(payload, indent=2, sort_keys=True)
    else:
        output = render_briefing_text(payload, dry_run=dry_run)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(output + ("\n" if not output.endswith("\n") else ""), encoding="utf-8")
    if not dry_run:
        try:
            result = dispatch_telegram(output)
        except Exception as exc:
            print("[telegram_dispatcher] ERROR: %s" % exc, file=sys.stderr)
            return 2
        print("[telegram_dispatcher] sent ok=%s http_status=%s" % (result["ok"], result["http_status"]))
        return 0
    print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
