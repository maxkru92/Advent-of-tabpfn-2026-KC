# Door 01 — Video Script (~3 minutes, natural narration pace)

**Krupp Capital · Advent of TabPFN-4 2026**

| | |
| --- | --- |
| **Door** | 01 — Go Big with TabPFN-4 (Binance Vision rebuild) |
| **Target length** | ~174 seconds at natural narration pace (target ≤180, shared hard cap 240) |
| **Format** | Screen recording (16:9, 1080p) + voice-over |
| **Assets** | `results/btc_ladder_pr_bss.png`, `results/btc_full_reliability.png`, `results/btc_bootstrap_bss.png`, `results/eth_ladder_pr_bss.png`, companion `.html` files, `results/metrics.json`, `results/demo_video.mp4`, `README.md` |

> **INTERIM CUT — cached live rungs only.** All numbers below are generated from `results/metrics.json`
> with `live_tabpfn_used: false` and cache status `partial` (7/8 keys; PENDING: BTC 1M v3.5).
> Declared baselines-only live arms: BTC 500k, BTC 1M, ETH 1M.
> Charged but not cached: BTCUSDT/v3.5/1M (1,492,413 credits, ProcessKilledBeforeCacheWrite); BTCUSDT/v3.5/250k (234,141 credits, DetachedProcessExitedBeforeCacheWrite;HTTP429OnRetry); daily spend 4,938,790 of 5,000,000 credits on 2026-12-22 UTC.
> Local TabPFN-3.5 1M attempt infeasible: MPS OOM at the ~19.7 GiB cap; CPU `fit_with_cache` unfinished after ~29 min; no local probabilities exist.
> Binance Vision data: CC BY-NC-SA 4.0, non-commercial, attribution Binance Vision, no endorsement.
>
> **Recorded demo:** [`results/demo_video.mp4`](results/demo_video.mp4) —
> 174.2 s, 1920×1080 (16:9), H.264 video + AAC stereo voice-over, 8.5 MB.
> Scene starts: ≈0:00 title, 0:07 dataset, 0:43 method & credit guard, 1:24 BTC ladder chart, 1:48 calibration reliability, 2:05 bootstrap & ETH & LSE, 2:39 takeaway. Generated reproducibly by
> [`src/record_demo_video.py`](src/record_demo_video.py): narration and deck numbers from
> `results/metrics.json`, shared local neural Kokoro voice `af_heart` (speed 1.2) from
> `../shared/tts_voice.py`, shared KC Terminal deck and ffmpeg pipeline from
> `../shared/demo_video.py`, optional `hex transcribe` check when `hex` is on PATH; no API calls.

## Scene plan

| Time | Visual | Voice-over |
| --- | --- | --- |
| 0:00–0:07 | Title card: Door 01 — Go Big with TabPFN-4 · Binance Vision rebuild · cached live TabPFN-4 (interim) or live TabPFN-4 | "Door 01: Go Big with TabPFN-4 on Binance Vision one-minute bars. Can it scale without leaking the future?" |
| 0:07–0:43 | Dataset card: Binance Vision Spot BTCUSDT + ETHUSDT 1m klines, 35 monthly zips per symbol, SHA-256 verified, microsecond timestamps handled, 24 PIT features, chronological 70/15/15 + embargo | "Binance Vision Spot klines for BTCUSDT and ETHUSDT, twenty twenty-four to twenty twenty-six: thirty-five monthly zips per symbol, SHA-256 verified. Each symbol gives 1,533,435 analysed one-minute rows. Twenty-four point-in-time features cover returns, volatility, range, volume and taker flow. The label is one if the close fifteen bars ahead is higher. Chronological split seventy, fifteen, fifteen; fifteen-bar embargo at both boundaries. Binance data is CC BY-NC-SA four point zero, non-commercial, no endorsement." |
| 0:43–1:24 | Method card: context ladder 10k..full BTC and 100k..full ETH; cached live TabPFN-4 v4_default n_estimators=4; TabPFN-3.5 at 1M if offered (local 1M attempt infeasible: MPS OOM at ~19.7 GiB cap, CPU unfinished after ~29 min; API v3.5 250k salvage charged without cache, HTTP 429 on retry; excluded from results); HistGB / LogReg / climatology baselines complete; preflight quotes, balance, cap, daily limit, retries; pending list | "Bitcoin runs from ten thousand to full context; Ethereum from one hundred thousand to full; the most recent rows, no shuffle. Primary arm: cached live TabPFN-4, vee four default, four estimators; HistGradientBoosting, Logistic Regression and climatology are complete baselines. The credit guard quotes, caps at 16,000,000, enforces a 5,000,000 daily limit, reserves, reconciles and aborts loudly. Local vee three point five one-M was infeasible and a two-fifty-K A-P-I salvage was charged without a cache; neither enters the results. 1 fit stays PENDING: BTC 1M v3.5. Declared baselines-only: BTC 500k, BTC 1M, ETH 1M." |
| 1:24–1:48 | Chart results/btc_ladder_pr_bss.png (cyan cached live TabPFN-4 PR-AUC and dashed BSS, red HistGB, blue LogReg) + side card: accuracy, fit/predict runtime, credits, hardware | "On the Bitcoin test split of 230,021 rows, cached live TabPFN-4 full context reaches accuracy 0.5206, PR-AUC 0.5226 and BSS +0.0033, against PR-AUC 0.5178 and BSS -0.0177 at ten thousand. Runtime, credits and hardware are on screen." |
| 1:48–2:05 | Chart results/btc_full_reliability.png (ECE10 decile reliability bins, full-context arms) | "At full context, TabPFN-4 ECE is 0.0096; HistGradientBoosting 0.0091; Logistic Regression 0.0108. Brier and BSS decide, so ranking without calibration does not win." |
| 2:05–2:39 | Charts results/btc_bootstrap_bss.png and results/eth_ladder_pr_bss.png + LSE optional note | "A thousand-replicate UTC-day bootstrap over 160 days gives a full-minus-ten-thousand BSS delta of +0.0210, interval +0.0171 to +0.0248. Ethereum cached live TabPFN-4 reaches PR-AUC 0.5314 and BSS +0.0049 on 1,533,435 cleaned rows. The optional LSE arm stays separate, never pooled, credited to London Strategic Edge." |
| 2:39–2:54 | Takeaway card + repository URL + OK — 0 findings + archived ES result note | "Takeaway: scale context with point-in-time discipline, report calibration next to ranking, and treat near-zero skill honestly. Cached rerun makes zero new API calls. Code Apache two; data CC BY-NC-SA four. Not a trading claim." |

## On-screen rules

- Label every result screen as **live TabPFN-4** when `live_tabpfn_used: true`; when `live_tabpfn_used: false`, label it **cached live TabPFN-4** and **LIVE CACHE / PENDING**.
- Show only repo-defined chronological `test`-split numbers; label the metric and split on screen.
- Always show a baseline (HistGradientBoosting or Logistic Regression) and a calibration metric (ECE10 or Brier) next to ranking metrics.
- Disclose: Binance Vision CC BY-NC-SA 4.0 non-commercial with no endorsement; LSE optional arm separate, never pooled, credit Data: London Strategic Edge; old ES result archived; no trading claim.
- Never show credentials, `.env` contents, raw cache paths, absolute local paths or environment files.

## Checklist

- [x] Within the 180-second target (174.2 s), 1920×1080, readable chart labels
- [x] Dataset, licence and embargo facts match `README.md` and `results/metrics.json`
- [x] All numbers generated from `results/metrics.json` (interim partial cache with PENDING markers)
- [x] Baseline, calibration metric and KC Terminal charts shown
- [x] Reproducible generator `src/record_demo_video.py` (Kokoro voice + shared `demo_video` pipeline, no API calls)
