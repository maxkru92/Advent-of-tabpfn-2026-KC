# Door 01 — Post-reset live run record (2026-12-22)

## Outcome (2026-12-22 00:53–01:57 UTC)

The UTC day reset at 2026-12-22 00:00 UTC. The raw TabPFN usage endpoint reported:

| Item | Value |
| --- | ---: |
| Monthly credits used / limit | 11,545,429 / 25,000,000 |
| Monthly credits remaining | 13,454,571 |
| Daily token limit (API `daily_token_limit`) | 5,000,000 |
| Daily tokens used before the run | 0 |
| Prior Labs limit increase received | no (so Path A was not available) |
| Path taken | Corrected Path B' (`results/live_scope.json` mode `path_b_prime`) |
| Deadline | 2026-12-22 23:59 CET = 22:59 UTC |

Fresh preflight before the run: `ok=True`, `committed=3,971,953`, `available_to_spend=12,028,047`, `remaining_plan_quoted=4,704,649`, `daily_limit=5,000,000`, `total_quoted=15,710,386`.

The run executed three quoted fits in this order:

| Fit | Quoted | Actual | Status |
| --- | ---: | ---: | --- |
| `ETHUSDT v4 full` | 2,984,826 | 2,984,826 | cached (`ok`) |
| `ETHUSDT v4 100k` | 227,410 | 227,410 | cached (`ok`) |
| `BTCUSDT v3.5 1M` | 1,492,413 | 1,492,413 | **charged, no cache** (`charged_no_cache`, `ProcessKilledBeforeCacheWrite`) |

The host command timeout killed the process while the `BTCUSDT v3.5 1M` call was completing. The API usage delta is exactly 4,704,649 credits (all three quotes), so the call was charged, but the prediction file was never written. The ledger was reconciled manually against the API usage: `spent=8,676,602`, `spent_today=4,704,649`, `reserved=0`, `daily_date=2026-12-22`.

The raw usage endpoint then reported `daily_tokens_used=4,704,649`, `daily_token_limit=5,000,000`, `daily_reset_time=2026-12-23 00:00:00 UTC`. The remaining daily budget (295,351) is less than the smallest remaining quote (1,492,413), and the daily reset is after the deadline. `BTCUSDT v3.5 1M` therefore cannot be re-run, and no further live fits were started.

Final live state: **7/8 declared live keys cached**, 1 PENDING (`BTCUSDT v3.5 1M`, charged but not cached), 3 declared **BASELINES ONLY** (`BTCUSDT v4 500k`, `BTCUSDT v4 1M`, `ETHUSDT v4 1M`). Monthly credits used / limit: 16,250,078 / 25,000,000. Run ledger spend: 8,676,602 credits.

## Declared scope (results/live_scope.json)

```bash
.venv/bin/python door-01-go-big-tabpfn4/src/write_scope.py --mode path_b_prime --reason "..."
```

- Cached live: BTCUSDT v4 full, 10k, 50k, 100k, 250k; ETHUSDT v4 full, 100k.
- PENDING: BTCUSDT v3.5 1M (charged 1,492,413, no cache; daily budget exhausted).
- BASELINES ONLY: BTCUSDT v4 500k, BTCUSDT v4 1M (duplicates the cached BTC v4 full top context), ETHUSDT v4 1M.

## Guard behaviour

The credit guard enforces:
- cumulative cap (`LIVE_CREDIT_CAP = 16,000,000`, ledger `spent` + `reserved` + new quote ≤ cap);
- monthly available budget (`available_to_spend = min(cap - committed, remaining)`);
- **daily budget** (`TABPFN_DAILY_CREDIT_LIMIT`, default 5,000,000, tracked as `daily_date` + `spent_today` in `results/credit_ledger.json`, rolled over at 00:00 UTC);
- reserve before each API call, reconcile against the actual usage delta after it, count retries;
- loud abort (`CREDIT GUARD ABORT` / `DAILY BUDGET ABORT`) before the API call when a quote would cross a limit. It never truncates rows and never changes `n_estimators`.

## Regenerate deliverables from the cache (0 new API calls)

```bash
.venv/bin/python door-01-go-big-tabpfn4/src/build_metrics.py --assemble
.venv/bin/python door-01-go-big-tabpfn4/src/plot_results.py
.venv/bin/python door-01-go-big-tabpfn4/src/make_readme.py
.venv/bin/python door-01-go-big-tabpfn4/src/record_demo_video.py --speed 1.15 --allow-partial  # labelled PENDING cut
```

## Final verification

```bash
.venv/bin/python -m pytest door-01-go-big-tabpfn4/tests -q
.venv/bin/python -m pytest tests -q
.venv/bin/python shared/security_scan.py
.venv/bin/python shared/submission_check.py --door door-01-go-big-tabpfn4
(cd door-01-go-big-tabpfn4 && ./run.sh)          # cache-only rerun; expect exit 0, 0 new API calls
```

## Optional LSE arm (last, user's own key)

Only with the user's own `LSE_API_KEY` in the environment:

```bash
set -a; . .env; set +a          # or export LSE_API_KEY in the shell
.venv/bin/python door-01-go-big-tabpfn4/src/lse.py
.venv/bin/python door-01-go-big-tabpfn4/src/build_metrics.py --assemble
.venv/bin/python door-01-go-big-tabpfn4/src/plot_results.py
.venv/bin/python door-01-go-big-tabpfn4/src/make_readme.py
```

Rules: code-only fetch; never commit LSE rows, features, labels, predictions, caches, fixtures or screenshots; aggregate metrics/charts only; credit "Data: London Strategic Edge"; never pooled; never called a public dataset. Without a key the arm stays `skipped_no_key` and `run.sh` passes.
