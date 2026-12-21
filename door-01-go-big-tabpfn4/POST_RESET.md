# Door 01 — Post-reset live completion plan

**Status at hand-off (2026-12-21, before 00:00 UTC):** live run stopped loudly at the daily token limit.

| Item | Value |
| --- | ---: |
| Monthly credits used / limit | 11,545,429 / 25,000,000 |
| Monthly credits remaining | 13,454,571 |
| Daily token limit (HTTP 429) | 5,000,000 (resets **2026-12-22 00:00 UTC = 01:00 CET**) |
| Cached live rungs (5/11) | BTCUSDT v4 full, 10k, 50k, 100k, 250k |
| Ledger spent in this run | 3,971,953 (each ok fit spent exactly its quote; 0 retries) |
| Failed attempt in ledger | `BTCUSDT/v4/500k`, quote 1,064,132, 0 used, 2 retries, HTTP 429 daily limit |
| Deadline | 2026-12-22 23:59 CET = 22:59 UTC |

The credit guard now enforces:
- cumulative cap (`LIVE_CREDIT_CAP = 16,000,000`, ledger `spent` + `reserved` + new quote ≤ cap);
- monthly available budget (`available_to_spend = min(cap - committed, remaining)`);
- **daily budget** (`TABPFN_DAILY_CREDIT_LIMIT`, default 5,000,000, tracked as `daily_date` + `spent_today` in `results/credit_ledger.json`, rolled over at 00:00 UTC);
- reserve before each API call, reconcile against the actual usage delta after it, count retries;
- loud abort (`CREDIT GUARD ABORT` / `DAILY BUDGET ABORT`) before the API call when a quote would cross a limit. It never truncates rows and never changes `n_estimators`.

Run all commands from the repository root (`/Users/maximiliankrupp/Documents/kruppcapital-workspace/Advent-of-tabpfn-2026-KC`).

## Step 0 — Wait for the reset, then refresh the free preflight

```bash
date -u                                   # must be >= 2026-12-22 00:00 UTC
.venv/bin/python door-01-go-big-tabpfn4/src/write_scope.py --mode full   # or option2 (see Path B)
.venv/bin/python door-01-go-big-tabpfn4/src/build_metrics.py --preflight 2>&1 | tee /tmp/door01_preflight_postreset.log
```

Check the output: `preflight ok=True`, `committed=3971953`, `daily_limit=5000000`, `remaining_plan_quoted` and `available_to_spend`.
If `preflight ok=False`, **stop and report**; do not run `--live`.

## Path A — Prior Labs raised the daily limit (full original plan)

Remaining plan: BTCUSDT v4 500k (1,064,132) + 1M (2,984,826) + v3.5 1M (1,492,413) + ETHUSDT v4 full/100k/1M (2,984,826 + 227,410 + 2,984,826) = **11,738,433 credits**. It fits the monthly available budget (12,028,047) but needs a daily limit ≥ 11,738,433.

```bash
export TABPFN_DAILY_CREDIT_LIMIT=<new limit from Prior Labs, >= 11738433>
.venv/bin/python door-01-go-big-tabpfn4/src/write_scope.py --mode full
.venv/bin/python door-01-go-big-tabpfn4/src/build_metrics.py --preflight 2>&1 | tee /tmp/door01_preflight_postreset.log
.venv/bin/python door-01-go-big-tabpfn4/src/build_metrics.py --live 2>&1 | tee /tmp/door01_live_postreset.log
```

`--live` skips cached keys (0 cost), runs the remaining six in full-first plan order and reconciles each call. If any `ABORT` or HTTP 429 appears, **stop and report**; do not lower `n_estimators` or truncate rows.

## Path B — Daily limit stays 5,000,000 (Option 2: TabPFN-3.5 included, BTC 500k baselines-only)

Subset that fits one 5M day: **BTCUSDT v4 1M (2,984,826) + BTCUSDT v3.5 1M (1,492,413) + ETHUSDT v4 100k (227,410) = 4,704,649 credits**.

With 5M/day and the deadline on the same UTC day, ETHUSDT v4 1M and full (2,984,826 each) cannot also run. So the declared scope is:

- **live:** BTCUSDT v4 full, 10k, 50k, 100k, 250k, 1M; BTCUSDT v3.5 1M; ETHUSDT v4 100k (8 keys; 5 already cached);
- **declared baselines-only:** BTCUSDT v4 500k, ETHUSDT v4 1M, ETHUSDT v4 full. Their baselines (HistGB, LogReg, climatology) are complete; README and charts label these rows **BASELINES ONLY** and the scope reason is stored in `results/live_scope.json`.

```bash
.venv/bin/python door-01-go-big-tabpfn4/src/write_scope.py --mode option2_drop_btc500k
.venv/bin/python door-01-go-big-tabpfn4/src/build_metrics.py --preflight 2>&1 | tee /tmp/door01_preflight_postreset.log
# verify: preflight ok=True, remaining_plan_quoted=4704649 <= available_to_spend, daily_limit=5000000
.venv/bin/python door-01-go-big-tabpfn4/src/build_metrics.py --live \
  --live-keys "BTCUSDT|v4|1M,BTCUSDT|v3.5|1M,ETHUSDT|v4|100k" \
  2>&1 | tee /tmp/door01_live_postreset.log
```

Expected log lines: `live run: new_api_calls=3 cache_hits=5 retries=0 actual_used=4704649 planned=3 skipped=3` and `assembled ... (live_tabpfn_used=True, keys 8/8)`.
If a `DAILY BUDGET ABORT` or HTTP 429 appears, **stop and report**; do not drop the guard.

## Step 2 — Regenerate all deliverables from the cache (0 new API calls)

```bash
.venv/bin/python door-01-go-big-tabpfn4/src/build_metrics.py --assemble
.venv/bin/python door-01-go-big-tabpfn4/src/plot_results.py
.venv/bin/python door-01-go-big-tabpfn4/src/make_readme.py
.venv/bin/python door-01-go-big-tabpfn4/src/record_demo_video.py --speed 1.15   # fail-closed: needs live_tabpfn_used=True
```

The recorder updates `VIDEO_SCRIPT.md`, `results/demo_video.mp4` and the README recorded-demo block from the new `results/metrics.json`. Update the `door-01-go-big-tabpfn4` entry in `tests/test_video_artifacts.py` with the new `duration`, `size_mib` and `scene_starts` printed by the recorder / `shared.demo_video.probe_video`.

## Step 3 — Final verification

```bash
.venv/bin/python -m pytest door-01-go-big-tabpfn4/tests -q
.venv/bin/python -m pytest tests -q
.venv/bin/python shared/security_scan.py
.venv/bin/python shared/submission_check.py --door door-01-go-big-tabpfn4
(cd door-01-go-big-tabpfn4 && ./run.sh)          # cache-only rerun; expect exit 0, 0 new API calls
```

Verify the rerun separately: `results/live_cache.npz`, `results/live_cache_meta.json` and `results/credit_ledger.json` hashes stay unchanged and `get_api_usage` stays at 15,710,386 used (mid-run) / final ledger value.

## Step 4 — Optional LSE arm (last, user's own key)

Only with the user's own `LSE_API_KEY` in the environment:

```bash
set -a; . .env; set +a          # or export LSE_API_KEY in the shell
.venv/bin/python door-01-go-big-tabpfn4/src/lse.py
.venv/bin/python door-01-go-big-tabpfn4/src/build_metrics.py --assemble
.venv/bin/python door-01-go-big-tabpfn4/src/plot_results.py
.venv/bin/python door-01-go-big-tabpfn4/src/make_readme.py
```

Rules: code-only fetch; never commit LSE rows, features, labels, predictions, caches, fixtures or screenshots; aggregate metrics/charts only; credit "Data: London Strategic Edge"; never pooled; never called a public dataset. Without a key the arm stays `skipped_no_key` and `run.sh` passes.
