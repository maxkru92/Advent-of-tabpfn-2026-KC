"""Tests for the credit guard: preflight, cap abort, reservation, retries, ledger."""
from __future__ import annotations

import json
from pathlib import Path

import pytest


def _contexts():
    return {
        "BTCUSDT": {
            "ladder": (10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, "full"),
            "n_test": 1000,
            "rungs": {
                "10k": {"label": "10k", "actual_rows": 10_000},
                "50k": {"label": "50k", "actual_rows": 50_000},
                "100k": {"label": "100k", "actual_rows": 100_000},
                "250k": {"label": "250k", "actual_rows": 250_000},
                "500k": {"label": "500k", "actual_rows": 500_000},
                "1M": {"label": "1M", "actual_rows": 1_000_000},
                "full": {"label": "full", "actual_rows": 1_040_000},
            },
        },
        "ETHUSDT": {
            "ladder": (100_000, 1_000_000, "full"),
            "n_test": 800,
            "rungs": {
                "100k": {"label": "100k", "actual_rows": 100_000},
                "1M": {"label": "1M", "actual_rows": 1_000_000},
                "full": {"label": "full", "actual_rows": 1_040_000},
            },
        },
    }


def _fake_usage():
    return {"raw": "fake", "used": 7_573_476, "limit": 25_000_000, "remaining": 17_426_524, "resets_utc": "2027-01-01 00:00:00 UTC"}


def _fake_quoter(n_train, n_test, n_features, model_path="v4_default", n_estimators=4):
    return {
        "estimated_cost": int(n_train * 1),
        "pricing_version": "test_pricing",
        "model_version": "v4",
        "model_path": model_path,
        "n_estimators": n_estimators,
        "n_train": n_train,
        "n_test": n_test,
        "n_features": n_features,
    }


def test_parse_usage(guard_module):
    parsed = guard_module.parse_usage(
        "Currently, you have used 7573476 of the allowed limit of 25000000 credits. The limit will reset at 2027-01-01 00:00:00 UTC."
    )
    assert parsed["used"] == 7_573_476
    assert parsed["limit"] == 25_000_000
    assert parsed["remaining"] == 17_426_524
    assert parsed["resets_utc"] == "2027-01-01 00:00:00 UTC"
    with pytest.raises(guard_module.CreditGuardError):
        guard_module.parse_usage("unexpected output")


def test_preflight_plan_and_checks(guard_module):
    preflight = guard_module.build_preflight(
        _contexts(),
        cap=12_000_000,
        usage_fetcher=_fake_usage,
        models_fetcher=lambda: ["v4_default", "v3.5_default"],
        quoter=_fake_quoter,
    )
    keys = [q["key"] for q in preflight["quotes"]]
    assert len(keys) == 11  # 7 BTC + 1 v3.5 @1M + 3 ETH
    assert "BTCUSDT|v4|full" in keys
    assert "BTCUSDT|v3.5|1M" in keys
    assert "ETHUSDT|v4|100k" in keys
    assert preflight["v35_available"] is True
    assert preflight["safe_cap"] == 12_000_000
    assert preflight["checks"]["full_quote_within_cap"] is True
    assert preflight["checks"]["total_quote_within_safe_cap"] is True
    assert preflight["ok"] is True
    # Every quote carries n_estimators=4 and actual test row count.
    assert all(q["n_estimators"] == 4 for q in preflight["quotes"])
    assert next(q for q in preflight["quotes"] if q["symbol"] == "BTCUSDT")["n_test"] == 1000


def test_preflight_skips_v35_when_not_offered(guard_module):
    preflight = guard_module.build_preflight(
        _contexts(),
        cap=12_000_000,
        usage_fetcher=_fake_usage,
        models_fetcher=lambda: ["v4_default"],
        quoter=_fake_quoter,
    )
    assert preflight["v35_available"] is False
    assert len(preflight["quotes"]) == 10
    assert "v35_note" in preflight


def test_preflight_aborts_loudly_when_full_quote_exceeds_cap(guard_module):
    preflight = guard_module.build_preflight(
        _contexts(),
        cap=1_000_000,  # full quote = 1,040,000*2 = 2,080,000 > cap
        usage_fetcher=_fake_usage,
        models_fetcher=lambda: ["v4_default", "v3.5_default"],
        quoter=_fake_quoter,
    )
    assert preflight["ok"] is False
    assert preflight["checks"]["full_quote_within_cap"] is False
    with pytest.raises(guard_module.CreditGuardError) as excinfo:
        guard_module.assert_preflight_ok(preflight)
    assert "PREFLIGHT ABORT" in str(excinfo.value)
    with pytest.raises(guard_module.CreditGuardError):
        guard_module.CreditGuard(preflight)


def test_guard_reserve_reconcile_retry_and_ledger(guard_module, tmp_path):
    preflight = guard_module.build_preflight(
        _contexts(),
        cap=12_000_000,
        usage_fetcher=_fake_usage,
        models_fetcher=lambda: ["v4_default", "v3.5_default"],
        quoter=_fake_quoter,
    )
    usage_state = {"used": 1_000}
    def usage_fetcher():
        return {"raw": "", "used": usage_state["used"], "limit": 25_000_000, "remaining": 25_000_000 - usage_state["used"], "resets_utc": None}

    ledger = tmp_path / "credit_ledger.json"
    guard = guard_module.CreditGuard(preflight, ledger_path=ledger, usage_fetcher=usage_fetcher, max_retries=2, sleep_fn=lambda _: None)
    key = "BTCUSDT|v4|10k"
    quote = 10_000
    attempts = {"n": 0}
    def flaky():
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("transient")
        usage_state["used"] += 9_500
        return "ok"
    result, entry = guard.run_call(key, flaky)
    assert result == "ok"
    assert entry["retries"] == 1
    assert entry["estimated_cost"] == quote
    assert entry["actual_used"] == 9_500
    assert guard.spent == 9_500
    assert guard.reserved == 0
    saved = json.loads(ledger.read_text(encoding="utf-8"))
    assert saved["spent"] == 9_500
    assert saved["entries"][0]["retries"] == 1

    # Permanent failure releases the reservation and marks the entry failed.
    def broken():
        raise RuntimeError("down")
    with pytest.raises(guard_module.CreditGuardError):
        guard.run_call("BTCUSDT|v4|50k", broken)
    assert guard.reserved == 0
    assert guard.spent == 9_500


def test_guard_daily_budget_abort_and_rollover(guard_module, tmp_path):
    preflight = guard_module.build_preflight(
        _contexts(),
        cap=12_000_000,
        usage_fetcher=_fake_usage,
        models_fetcher=lambda: ["v4_default", "v3.5_default"],
        quoter=_fake_quoter,
    )
    day = {"value": "2026-12-22"}
    usage_state = {"used": 1_000}

    def usage_fetcher():
        return {"raw": "", "used": usage_state["used"], "limit": 25_000_000, "remaining": 25_000_000 - usage_state["used"], "resets_utc": None}

    ledger = tmp_path / "credit_ledger.json"
    guard = guard_module.CreditGuard(
        preflight,
        ledger_path=ledger,
        usage_fetcher=usage_fetcher,
        max_retries=0,
        sleep_fn=lambda _: None,
        daily_limit=1_100_000,
        today_fn=lambda: day["value"],
    )

    def ok_call(cost):
        def fn():
            usage_state["used"] += cost
            return "ok"
        return fn

    guard.run_call("BTCUSDT|v4|full", ok_call(1_040_000))
    assert guard.spent_today == 1_040_000
    # Next quote exceeds the daily limit: abort loudly before any API call.
    called = {"n": 0}
    def never_called():
        called["n"] += 1
        return "no"
    with pytest.raises(guard_module.CreditGuardError) as excinfo:
        guard.run_call("ETHUSDT|v4|100k", never_called)
    assert "DAILY BUDGET ABORT" in str(excinfo.value)
    assert called["n"] == 0
    assert guard.reserved == 0
    saved = json.loads(ledger.read_text(encoding="utf-8"))
    assert saved["daily_limit"] == 1_100_000
    assert saved["spent_today"] == 1_040_000
    # After 00:00 UTC the daily counter rolls over, cumulative spend stays.
    day["value"] = "2026-12-23"
    guard.run_call("ETHUSDT|v4|100k", ok_call(100_000))
    assert guard.spent_today == 100_000
    assert guard.spent == 1_140_000


def test_preflight_uses_ledger_and_skips_for_resume(guard_module):
    contexts = _contexts()
    full = guard_module.build_preflight(
        contexts,
        cap=16_000_000,
        usage_fetcher=_fake_usage,
        models_fetcher=lambda: ["v4_default", "v3.5_default"],
        quoter=_fake_quoter,
    )
    completed = ["BTCUSDT|v4|full", "BTCUSDT|v4|10k", "BTCUSDT|v4|50k", "BTCUSDT|v4|100k", "BTCUSDT|v4|250k"]
    spent = sum(q["estimated_cost"] for q in full["quotes"] if q["key"] in completed)
    resumed = guard_module.build_preflight(
        contexts,
        cap=16_000_000,
        usage_fetcher=lambda: {"raw": "", "used": 11_545_429, "limit": 25_000_000, "remaining": 13_454_571, "resets_utc": "2027-01-01 00:00:00 UTC"},
        models_fetcher=lambda: ["v4_default", "v3.5_default"],
        quoter=_fake_quoter,
        committed_credits=spent,
        completed_keys=completed,
        skipped_keys=["ETHUSDT|v4|1M", "ETHUSDT|v4|full"],
    )
    assert resumed["ok"] is True
    assert resumed["checks"]["remaining_plan_within_available"] is True
    assert resumed["available_to_spend"] == min(16_000_000 - spent, 13_454_571)
    assert resumed["remaining_plan_quoted"] == sum(
        q["estimated_cost"] for q in full["quotes"] if q["key"] not in completed and q["key"] not in {"ETHUSDT|v4|1M", "ETHUSDT|v4|full"}
    )


def test_guard_rejects_unquoted_key(guard_module, tmp_path):
    preflight = guard_module.build_preflight(
        _contexts(),
        cap=12_000_000,
        usage_fetcher=_fake_usage,
        models_fetcher=lambda: ["v4_default"],
        quoter=_fake_quoter,
    )
    guard = guard_module.CreditGuard(preflight, ledger_path=tmp_path / "l.json", usage_fetcher=_fake_usage)
    with pytest.raises(guard_module.CreditGuardError):
        guard.run_call("NO_SUCH_KEY", lambda: 1)
