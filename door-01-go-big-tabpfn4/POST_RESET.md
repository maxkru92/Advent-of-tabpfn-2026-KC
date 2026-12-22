# Door 01 — Post-reset live run record (2026-12-22)

## Outcome (2026-12-22 00:53–02:05 UTC)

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

### First run: ETHUSDT v4 and BTCUSDT v3.5 1M (00:53–01:57 UTC)

| Fit | Quoted | Actual | Status |
| --- | ---: | ---: | --- |
| `ETHUSDT v4 full` | 2,984,826 | 2,984,826 | cached (`ok`) |
| `ETHUSDT v4 100k` | 227,410 | 227,410 | cached (`ok`) |
| `BTCUSDT v3.5 1M` | 1,492,413 | 1,492,413 | **charged, no cache** (`charged_no_cache`, `ProcessKilledBeforeCacheWrite`) |

The host command timeout killed the process while the `BTCUSDT v3.5 1M` call was completing. The API usage delta is exactly 4,704,649 credits (all three quotes), so the call was charged, but the prediction file was never written.

### Local TabPFN-3.5 1M feasibility attempt (01:15–02:01 UTC)

After the `BTCUSDT v3.5 1M` cache miss, the local TabPFN-3.5 base weights were checked (read-only inspection; no repository changes, no LSE rows): `tabpfn` 10.3.0 in MDQO and 10.4.0 in the Advent venv, `torch` 2.15.0, checkpoint `~/Library/Caches/tabpfn/tabpfn-v3.5-20260909.safetensors` (876,027,932 bytes, SHA-256 `ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3`), architecture `tabpfn_v3_5`, `MAX_NUMBER_OF_SAMPLES=1,000,000`. Hardware: Apple M3 Max, 14 CPU cores, 36 GB RAM.

The 1M-context fit is **not feasible on this machine**:

- **MPS, `n_estimators=1`, 1,000,000 context rows, 100 query rows:** `fit` preprocessors succeeded in ~0.6 s; `predict` hit `TabPFNMPSOutOfMemoryError` (MPS allocated 17.40 GiB + other 1.11 GiB; max allowed 19.66 GiB; tried to allocate 3.88 GiB).
- **MPS, `fit_with_cache`, int8, `kv_cache_on_host=True`, `keep_cache_on_device=False`, 100 query rows:** OOM during the cache build itself (MPS allocated 16.65 GiB + other 1.10 GiB; max 19.66 GiB; tried 3.88 GiB). Even one estimator cannot build the 1M KV cache.
- **CPU, `fit_with_cache`, int8, `n_estimators=1`, 100 query rows:** process ran ~29 minutes (CPU ~950%, RSS peaked ~18.9 GB, ~20 GB swap) and was terminated before the fit finished; no predict timing was produced. Four estimators plus 230,021 query rows cannot finish comfortably with hours of buffer.

No local 1M probabilities exist. `BTCUSDT v3.5 1M` therefore stays PENDING.

### API v3.5 250k salvage attempt (02:05 UTC)

A fresh guard check quoted `BTCUSDT|v3.5|250k` at **234,141 credits** (v3.5, 250,000 train rows, 230,021 test rows, `n_estimators=4`) against a daily remainder of 295,351 credits (used 4,704,649 of 5,000,000; monthly usage 16,250,078). This was inside the daily budget and is the only fallback within the remaining daily credits; it is outside the declared 8-key live scope.

- A detached guarded process was started; it wrote only the guard log line and exited before writing the cache (`DetachedProcessExitedBeforeCacheWrite`). The ledger reserved 234,141 credits.
- One direct guarded retry was attempted; the API returned `RuntimeError: Fail to call submit_predict_job: [HTTP 429] Daily usage limit reached. Your daily limit is 5000000 tokens. Resets at 2026-12-23 00:00:00 UTC... Report trace ID: dff687810455460eb12e6314aee0f26a.` No cache was written.
- Actual API usage increased by exactly 234,141 credits: daily 4,704,649 → **4,938,790**, monthly 16,250,078 → **16,484,219**. The charge is real, so the ledger was reconciled: `spent=8,910,743`, `spent_today=4,938,790`, `reserved=0`, `daily_date=2026-12-22`; new entry `BTCUSDT|v3.5|250k` with `actual_used=234,141`, `status=charged_no_cache`, `error=DetachedProcessExitedBeforeCacheWrite;HTTP429OnRetry`.

The raw usage endpoint then reported `daily_tokens_used=4,938,790`, `daily_token_limit=5,000,000`, `daily_reset_time=2026-12-23 00:00:00 UTC`, `monthly_tokens_used=16,484,219`, `monthly_token_limit=25,000,000`. The remaining daily budget is **61,210** credits, and the daily reset is after the deadline. No further live fits were started; no retries remain.

### Final live state

- **Cached live: 7/8 declared live keys** — BTCUSDT v4 full, 10k, 50k, 100k, 250k; ETHUSDT v4 full, 100k.
- **PENDING (declared): 1** — `BTCUSDT v3.5 1M` (charged 1,492,413, no cache; local 1M attempt proven infeasible).
- **Charged but not cached, outside declared scope: 1** — `BTCUSDT v3.5 250k` guarded salvage (charged 234,141, no cache, HTTP 429 on retry, trace ID `dff687810455460eb12e6314aee0f26a`); excluded from every metric.
- **BASELINES ONLY (declared): 3** — `BTCUSDT v4 500k`, `BTCUSDT v4 1M`, `ETHUSDT v4 1M`.
- **Ledger:** `spent=8,910,743` credits (cached fits 7,184,189; charged-no-cache 1,726,554), `reserved=0`, `spent_today=4,938,790` of 5,000,000 daily limit; actual API monthly usage 16,484,219 of 25,000,000 (monthly remaining 8,515,781); remaining daily 61,210 (resets after deadline).
- `meta.live_tabpfn_used = false`; `meta.live_cache.status = "partial"`; no scope revision flips `live_tabpfn_used` to true.

## Declared scope (results/live_scope.json)

```bash
.venv/bin/python door-01-go-big-tabpfn4/src/write_scope.py --mode path_b_prime --reason "..."
```

- Cached live: BTCUSDT v4 full, 10k, 50k, 100k, 250k; ETHUSDT v4 full, 100k.
- PENDING: BTCUSDT v3.5 1M (charged 1,492,413, no cache; daily budget exhausted; local 1M infeasible).
- Excluded salvage: BTCUSDT v3.5 250k API (charged 234,141, no cache; HTTP 429 on retry).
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
.venv/bin/python door-01-go-big-tabpfn4/src/record_demo_video.py --speed 1.2 --allow-partial  # labelled PENDING cut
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
