#!/usr/bin/env python3
"""TabPFN credit guard: preflight quotes, reservations, reconciliation, retries.

Preflight (free, no data upload) calls ``get_api_usage``,
``TabPFNClassifier.list_available_models`` and ``estimate_cost`` for every
planned fit before any live fit. The run aborts loudly when the full-context
quote or the total planned quote exceeds the safe cap or the remaining
balance. Reservations are taken before each call and reconciled with the
actual usage delta after it; retries are counted.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from . import config
except ImportError:  # direct script execution
    import config  # type: ignore

_USAGE_RE = re.compile(r"used\s+([\d,]+)\s+of\s+the\s+allowed\s+limit\s+of\s+([\d,]+)\s+credits", re.I)
_RESET_RE = re.compile(r"reset\s+at\s+([0-9T:\-\s]+?UTC)", re.I)

MODEL_VERSION_FOR_PATH = {
    config.V4_MODEL_PATH: "v4",
    config.V35_MODEL_PATH: "v3.5",
}


class CreditGuardError(RuntimeError):
    """Raised when a live credit guard check aborts the run."""


def parse_usage(text: str) -> Dict[str, Any]:
    match = _USAGE_RE.search(str(text or ""))
    if not match:
        raise CreditGuardError("cannot parse get_api_usage output: %r" % (str(text)[:200],))
    used = int(match.group(1).replace(",", ""))
    limit = int(match.group(2).replace(",", ""))
    reset = _RESET_RE.search(str(text))
    return {
        "raw": str(text).strip(),
        "used": used,
        "limit": limit,
        "remaining": max(0, limit - used),
        "resets_utc": reset.group(1).strip() if reset else None,
    }


def _utc_today() -> str:
    return time.strftime("%Y-%m-%d", time.gmtime())


def _ensure_token() -> None:
    """Load the hosted TabPFN token from environment or repo-root .env."""
    import tabpfn_client  # type: ignore

    token = os.getenv("TABPFN_TOKEN") or os.getenv("TABPFN_API_KEY")
    if not token:
        try:
            from dotenv import load_dotenv  # type: ignore

            load_dotenv(config.REPO_ROOT / ".env", override=False)
        except Exception:
            pass
        token = os.getenv("TABPFN_TOKEN") or os.getenv("TABPFN_API_KEY")
    if not token:
        raise CreditGuardError("TABPFN_TOKEN or TABPFN_API_KEY is required for preflight/live calls")
    tabpfn_client.set_access_token(token)


def fetch_usage() -> Dict[str, Any]:
    import tabpfn_client  # type: ignore

    _ensure_token()
    return parse_usage(tabpfn_client.get_api_usage())


def fetch_available_models() -> List[str]:
    from tabpfn_client import TabPFNClassifier  # type: ignore

    _ensure_token()
    return list(TabPFNClassifier.list_available_models())


def quote_fit(
    n_train: int,
    n_test: int,
    n_features: int,
    model_path: str = config.V4_MODEL_PATH,
    n_estimators: int = config.N_ESTIMATORS,
) -> Dict[str, Any]:
    """Server-side estimate_cost quote (dimensions only; no data upload)."""
    from tabpfn_client import estimate_cost  # type: ignore

    _ensure_token()
    version = MODEL_VERSION_FOR_PATH.get(model_path)
    if version is None:
        raise CreditGuardError("no estimate_cost model_version mapping for %s" % model_path)
    X_train = np.zeros((int(n_train), int(n_features)), dtype=np.float32)
    X_test = np.zeros((int(n_test), int(n_features)), dtype=np.float32)
    response = estimate_cost(
        X_train,
        X_test,
        model_version=version,
        n_estimators=int(n_estimators),
    )
    return {
        "estimated_cost": int(response.estimated_cost),
        "pricing_version": str(getattr(response, "pricing_version", "")),
        "model_version": version,
        "model_path": model_path,
        "n_estimators": int(n_estimators),
        "n_train": int(n_train),
        "n_test": int(n_test),
        "n_features": int(n_features),
    }


def _rung_label(requested: object) -> str:
    if requested == "full":
        return "full"
    value = int(requested)
    if value >= 1_000_000 and value % 1_000_000 == 0:
        return "%dM" % (value // 1_000_000)
    return "%dk" % (value // 1000)


def make_plan(
    contexts: Dict[str, Dict[str, Any]],
    available_models: List[str],
    n_features: int = len(config.FEATURE_COLUMNS),
) -> List[Dict[str, Any]]:
    """Build the list of planned live fits (BTC ladder, v3.5 @1M, ETH ladder)."""
    plan: List[Dict[str, Any]] = []
    for symbol, info in contexts.items():
        ladder = info["ladder"]
        n_test = int(info["n_test"])
        # Full-first order: secure the full-context fit before smaller rungs.
        ordered = sorted(ladder, key=lambda r: 0 if r == "full" else 1, reverse=False)
        for rung in ordered:
            label = _rung_label(rung)
            n_train = int(info["rungs"][label]["actual_rows"])
            plan.append(
                {
                    "key": "%s|v4|%s" % (symbol, label),
                    "symbol": symbol,
                    "label": label,
                    "model_path": config.V4_MODEL_PATH,
                    "n_train": n_train,
                    "n_test": n_test,
                    "n_features": n_features,
                    "n_estimators": config.N_ESTIMATORS,
                    "kind": "ladder",
                }
            )
        if symbol == config.PRIMARY_SYMBOL and config.V35_MODEL_PATH in available_models and "1M" in info["rungs"]:
            plan.append(
                {
                    "key": "%s|v3.5|1M" % symbol,
                    "symbol": symbol,
                    "label": "1M",
                    "model_path": config.V35_MODEL_PATH,
                    "n_train": int(info["rungs"]["1M"]["actual_rows"]),
                    "n_test": n_test,
                    "n_features": n_features,
                    "n_estimators": config.N_ESTIMATORS,
                    "kind": "v3.5_support",
                }
            )
    return plan


def build_preflight(
    contexts: Dict[str, Dict[str, Any]],
    cap: int = config.LIVE_CREDIT_CAP,
    usage_fetcher: Callable[[], Dict[str, Any]] = fetch_usage,
    models_fetcher: Callable[[], List[str]] = fetch_available_models,
    quoter: Callable[..., Dict[str, Any]] = quote_fit,
    committed_credits: int = 0,
    completed_keys: Sequence[str] = (),
    skipped_keys: Sequence[str] = (),
) -> Dict[str, Any]:
    """Run the full preflight: usage, available models, quotes, safe cap.

    ``committed_credits`` is what this run already spent (from the ledger).
    ``completed_keys`` are preflight keys already in the prediction cache and
    ``skipped_keys`` are declared baselines-only keys; both are excluded from
    the remaining-plan quote that is checked against the available budget.
    """
    usage = usage_fetcher()
    models = models_fetcher()
    plan = make_plan(contexts, models)
    quotes: List[Dict[str, Any]] = []
    for item in plan:
        quote = quoter(
            item["n_train"],
            item["n_test"],
            item["n_features"],
            model_path=item["model_path"],
            n_estimators=item["n_estimators"],
        )
        quotes.append(dict(item, **quote))
    total_quoted = int(sum(q["estimated_cost"] for q in quotes))
    remaining = int(usage["remaining"])
    committed = max(0, int(committed_credits))
    safe_cap = int(min(int(cap), remaining + committed))
    available_to_spend = int(max(0, min(int(cap) - committed, remaining)))
    done = set(completed_keys or ())
    skip = set(skipped_keys or ())
    remaining_plan_quoted = int(sum(q["estimated_cost"] for q in quotes if q["key"] not in done and q["key"] not in skip))
    v35_available = config.V35_MODEL_PATH in models
    full_quotes = [q for q in quotes if q["label"] == "full" and q["kind"] == "ladder"]
    full_quote_max = int(max((q["estimated_cost"] for q in full_quotes), default=0))
    preflight = {
        "usage": usage,
        "available_models": list(models),
        "v35_available": bool(v35_available),
        "cap": int(cap),
        "committed_credits": committed,
        "remaining_credits": remaining,
        "safe_cap": safe_cap,
        "available_to_spend": available_to_spend,
        "quotes": quotes,
        "total_quoted": total_quoted,
        "remaining_plan_quoted": remaining_plan_quoted,
        "completed_keys": sorted(done),
        "skipped_keys": sorted(skip),
        "full_quote_max": full_quote_max,
        "planned_fits": len(quotes),
        "daily_limit": int(config.DAILY_CREDIT_LIMIT),
        "quote_rule": (
            "estimate_cost with model_version v4/v3.5, n_estimators=4, actual context rows and "
            "actual test rows; only shapes are sent, no data upload, no quota consumed."
        ),
    }
    if not v35_available:
        preflight["v35_note"] = "%s not offered by list_available_models; TabPFN-3.5 arm skipped." % config.V35_MODEL_PATH
    checks: Dict[str, Any] = {
        "full_quote_within_cap": bool(full_quote_max <= int(cap)),
        "total_quote_within_safe_cap": bool(total_quoted <= safe_cap),
        "remaining_plan_within_available": bool(remaining_plan_quoted <= available_to_spend),
    }
    preflight["checks"] = checks
    preflight["ok"] = all(checks.values())
    return preflight


def assert_preflight_ok(preflight: Dict[str, Any]) -> None:
    if not preflight.get("ok"):
        raise CreditGuardError(
            "PREFLIGHT ABORT: quotes exceed the guard. full_quote_max=%s cap=%s "
            "total_quoted=%s safe_cap=%s remaining=%s checks=%s"
            % (
                preflight.get("full_quote_max"),
                preflight.get("cap"),
                preflight.get("total_quoted"),
                preflight.get("safe_cap"),
                preflight.get("remaining_credits"),
                preflight.get("checks"),
            )
        )


class CreditGuard:
    """Reserve before each call, reconcile after, count retries, persist ledger."""

    def __init__(
        self,
        preflight: Dict[str, Any],
        ledger_path: Optional[Path] = None,
        usage_fetcher: Callable[[], Dict[str, Any]] = fetch_usage,
        max_retries: int = config.MAX_RETRIES,
        sleep_fn: Callable[[float], None] = time.sleep,
        daily_limit: Optional[int] = config.DAILY_CREDIT_LIMIT,
        today_fn: Optional[Callable[[], str]] = None,
    ) -> None:
        assert_preflight_ok(preflight)
        self.preflight = preflight
        self.cap = int(preflight["cap"])
        self.safe_cap = int(preflight["safe_cap"])
        self.ledger_path = Path(ledger_path) if ledger_path is not None else None
        self.usage_fetcher = usage_fetcher
        self.max_retries = int(max_retries)
        self.sleep_fn = sleep_fn
        self.daily_limit = None if daily_limit is None else int(daily_limit)
        self.today_fn = today_fn or _utc_today
        self.daily_date = self.today_fn()
        self.spent_today = 0
        self.reserved = 0
        self.spent = 0
        self.entries: List[Dict[str, Any]] = []
        self._quotes = {q["key"]: q for q in preflight.get("quotes", [])}
        self._load()

    # -- persistence -----------------------------------------------------
    def _load(self) -> None:
        if self.ledger_path is not None and self.ledger_path.is_file():
            try:
                data = json.loads(self.ledger_path.read_text(encoding="utf-8"))
                self.entries = list(data.get("entries", []))
                self.spent = int(data.get("spent", 0))
                if data.get("daily_date") == self.daily_date:
                    self.spent_today = int(data.get("spent_today", 0))
                elif "daily_date" not in data:
                    # Older ledger without daily fields: attribute all ok entries to the file's UTC day.
                    try:
                        mtime_day = time.strftime("%Y-%m-%d", time.gmtime(self.ledger_path.stat().st_mtime))
                    except OSError:
                        mtime_day = ""
                    if mtime_day == self.daily_date:
                        self.spent_today = int(sum(int(e.get("actual_used") or 0) for e in self.entries if e.get("status") == "ok"))
            except Exception:
                self.entries = []
                self.spent = 0
                self.spent_today = 0

    def _persist(self) -> None:
        if self.ledger_path is None:
            return
        payload = {
            "cap": self.cap,
            "safe_cap": self.safe_cap,
            "daily_limit": self.daily_limit,
            "daily_date": self.daily_date,
            "spent_today": int(self.spent_today),
            "spent": int(self.spent),
            "reserved": int(self.reserved),
            "entries": self.entries,
        }
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.ledger_path.with_name(self.ledger_path.name + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(self.ledger_path)

    # -- reservation -----------------------------------------------------
    def _roll_daily(self) -> None:
        today = self.today_fn()
        if today != self.daily_date:
            self.daily_date = today
            self.spent_today = 0
            self._persist()

    def reserve(self, key: str, quote: int) -> None:
        quote = int(quote)
        self._roll_daily()
        if self.spent + self.reserved + quote > self.cap:
            raise CreditGuardError(
                "CREDIT GUARD ABORT before %s: spent %d + reserved %d + quote %d > cap %d"
                % (key, self.spent, self.reserved, quote, self.cap)
            )
        if self.spent + self.reserved + quote > self.safe_cap:
            raise CreditGuardError(
                "CREDIT GUARD ABORT before %s: spent %d + reserved %d + quote %d > safe cap %d"
                % (key, self.spent, self.reserved, quote, self.safe_cap)
            )
        if self.daily_limit is not None and self.spent_today + quote > self.daily_limit:
            raise CreditGuardError(
                "DAILY BUDGET ABORT before %s: spent today %d + quote %d > daily limit %d "
                "(resets 00:00 UTC; date %s). No rows truncated, n_estimators unchanged."
                % (key, self.spent_today, quote, self.daily_limit, self.daily_date)
            )
        self.reserved += quote
        self._persist()

    def release(self, quote: int) -> None:
        self.reserved = max(0, self.reserved - int(quote))
        self._persist()

    def reconcile(self, key: str, quote: int, actual_used: int, retries: int, status: str) -> Dict[str, Any]:
        quote = int(quote)
        self.reserved = max(0, self.reserved - quote)
        actual = max(0, int(actual_used))
        self.spent += actual
        if self.today_fn() != self.daily_date:
            self.daily_date = self.today_fn()
            self.spent_today = 0
        self.spent_today += actual
        entry = {
            "key": key,
            "estimated_cost": quote,
            "actual_used": actual,
            "retries": int(retries),
            "status": status,
            "over_quote": bool(actual > quote),
        }
        self.entries.append(entry)
        self._persist()
        return entry

    def cached_credits(self, key: str) -> int:
        total = 0
        for entry in self.entries:
            if entry.get("key") == key and entry.get("status") == "ok":
                total += int(entry.get("actual_used") or entry.get("estimated_cost") or 0)
        return total

    # -- guarded call ----------------------------------------------------
    def run_call(self, key: str, fn: Callable[[], Any]) -> Tuple[Any, Dict[str, Any]]:
        """Reserve, run with retries, reconcile against the usage delta."""
        quote_row = self._quotes.get(key)
        if quote_row is None:
            raise CreditGuardError("no preflight quote for %s; refusing to call live API" % key)
        quote = int(quote_row["estimated_cost"])
        self.reserve(key, quote)
        before = int(self.usage_fetcher()["used"])
        retries = 0
        last_error: Optional[BaseException] = None
        result: Any = None
        for attempt in range(self.max_retries + 1):
            try:
                result = fn()
                last_error = None
                break
            except Exception as exc:  # noqa: BLE001 - retried and re-raised
                last_error = exc
                if attempt < self.max_retries:
                    retries += 1
                    self.sleep_fn(float(2 ** attempt))
        if last_error is not None:
            self.release(quote)
            self.entries.append(
                {
                    "key": key,
                    "estimated_cost": quote,
                    "actual_used": 0,
                    "retries": retries,
                    "status": "failed",
                    "error": type(last_error).__name__,
                }
            )
            self._persist()
            raise CreditGuardError("live call %s failed after %d retries: %s" % (key, retries, last_error)) from last_error
        after = int(self.usage_fetcher()["used"])
        actual = max(0, after - before)
        entry = self.reconcile(key, quote, actual, retries, "ok")
        return result, entry
