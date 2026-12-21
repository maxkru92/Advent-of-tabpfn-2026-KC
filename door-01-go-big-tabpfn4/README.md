# Door 01 — Go Big with TabPFN-4 (Binance rebuild)

**Status: PENDING LIVE RUN.** Baseline/offline numbers below are real and
reproducible; TabPFN-4 ladder numbers are added only from
`results/metrics.json` after the credit-guarded live run — never hand-typed.

## Why rebuild
The first Door 01 used 107,969 internal-cache ES rows (max context 74,579),
below the brief's public few-hundred-thousand-row minimum. This rebuild uses
public data at million-row scale. The legacy ES results remain in git history
and `results/metrics.json` of the previous version; nothing was deleted silently.

## Datasets (public, key-free)
- **BTCUSDT 1m**, Binance Vision Spot, 2024-01..2026-11: 1,533,600 raw rows,
  1,533,315 feature rows, train 1,073,326 / validation 229,987 / test 230,002
  (chronological 70/15/15, 15-bar embargo both boundaries, 0 gaps >60s).
- **ETHUSDT 1m**, same protocol/window: second public dataset (reduced ladder
  100k/1M/full if credits are tight) for the ">1 dataset" standout.
- Download + SHA-256 verification: `src/prepare_binance.py`; per-file URLs and
  hashes in `data/MANIFEST-<SYMBOL>.json`. Data parquet is gitignored —
  judges rerun the download (one command, no key).

## Licence disclosure
Binance Vision public data is used under **CC BY-NC-SA 4.0** with attribution
to Binance; derived artefacts (feature parquet, charts) carry the same
licence, no endorsement or Binance logo is implied, and the code licence
(Apache-2.0) is separate. The optional LSE validation arm
(`src/lse_validation.py`) fetches with the reader's own `LSE_API_KEY` under
the LSE personal-use licence: **no LSE rows, features, labels, predictions,
caches, fixtures or screenshots are distributed** — aggregate metrics only,
credited "Data: London Strategic Edge". The LSE arm never counts as the
public brief dataset and is never pooled with Binance. `run.sh` passes
without `LSE_API_KEY` (arm skipped, not failed).

## Protocol
24 point-in-time features (returns, realised vol, range, close location,
volume/trade/taker-flow, time-of-day/weekday cyclical; no RSI/SMA),
target `y = 1[close(t+15) > close(t)]`, context = most recent k train rows
(scaling protocol; drift caveat: larger contexts reach further into older
regimes — prevalence per split/year in the manifest), ladder
10k/50k/100k/250k/500k/1M/full, metrics accuracy/ROC/PR/Brier/BSS vs context
climatology/log-loss/ECE10, 1,000 UTC-day block bootstrap paired CIs,
disjoint step=15 check, baselines HistGB/LogReg/climatology, TabPFN-3.5 arm
at 1M if available. Credit guard: `estimate_cost` + `get_api_usage` before
every fit, reserve-before-call, reconcile after, retries count against cap,
abort loudly if quote > cap (never silently truncate); cap decision is the
owner's. Runtime/hardware/credits recorded per rung; server hardware is
hosted-API and not disclosed.

## Offline baseline results (real, reproducible)
BTCUSDT full context (1,073,326): HistGB ROC 0.5326 / Brier 0.2492 /
BSS +0.0035; LogReg ROC 0.5214 / Brier 0.2497 / BSS +0.0013;
climatology Brier 0.2500. Scaling is monotone-ish in Brier for HistGB
(10k: 0.2702 → full: 0.2492). Full table in `results/metrics.json`
(mode `offline_demo_baselines_only` until the live run replaces it).

## Reproduce
```bash
bash run.sh                                    # download + baselines, no key
python3 src/benchmark_scaling.py --preflight-only   # quotes, needs token
python3 src/benchmark_scaling.py --live --compare-v35 --credit-cap 2000000
```
