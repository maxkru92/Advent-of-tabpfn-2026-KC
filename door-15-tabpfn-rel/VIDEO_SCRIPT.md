# Door 15 — Video Script (90 seconds)

**Krupp Capital · Advent of TabPFN-4 2026**

| | | |
| --- | --- | --- |
| **Door** | 15 — TabPFN REL (relational benchmark) |
| **Target length** | 90 seconds (hard cap 120) |
| **Format** | Screen recording (16:9, 1080p) + voice-over |
| **Assets** | `results/rel_vs_flattened_gbdt.png`, `results/rel_vs_flattened_gbdt.html`, `results/metrics.json`, `results/timing.json`, `README.md` |

> All numbers below are from the **live hosted TabPFN-4 / TabPFN-Rel** run
> (`results/metrics.json`, `execution_mode = "live"`, `live_tabpfn_used = true`):
> Manual PIT + TabPFN-4 via `tabpfn-client` (`v4_default`) and TabPFN-Rel via
> `tabpfn-rel` (`TabPFNRel(model="client")`). Say "live hosted TabPFN-4" on screen.

## Scene plan

| Time | Visual | Voice-over |
| --- | --- | --- |
| 0:00–0:08 | Title card: Door 15 — TabPFN REL · `Krupp Capital · Advent of TabPFN-4 2026` | "A forecast is only as good as its confidence — and a relational pipeline is only as good as its leakage discipline." |
| 0:08–0:20 | Dataset card: `door15_rel_vol_regime.parquet` — 4,164 hourly rows, 21 features, 601 sessions, splits 2,915 / 625 / 624 | "Door 15 gives us 4,164 hourly volatility-regime rows with 21 features on the official chronological 70/15/15 split." |
| 0:20–0:38 | Relational schema diagram: 4 tables — `market_sessions` (601 rows), `es_hourly_bars` (4,164), `vix_term_structure` (4,164), `gex_microstructure` (4,164, PIT proxies); RPI view note | "We decompose the panel into four linked tables — sessions, ES bars, VIX term structure, and a GEX proxy table, because the shared dataset has no raw dealer gamma. The live TabPFN-Rel run maps this to a point-in-time RPI star schema with a one-second post-close anchor." |
| 0:38–0:54 | Pipeline / code walkthrough: live `tabpfn-client` v4_default + `TabPFNRel(model="client")` RPI context vs manual merges + 18 handcrafted features (`manual_flattening.py`) | "Two live hosted arms: Manual PIT plus TabPFN-4, and TabPFN-Rel on the four-table schema; plus a red-team leaky join that removes the temporal cutoff on purpose." |
| 0:54–1:12 | Result chart `results/rel_vs_flattened_gbdt.png` (KC Terminal Card: grouped PR-AUC / BSS bars, violet LOC line, gold NO-SKILL threshold, bottom legend, five arms) | "On the official test split, live Manual PIT plus TabPFN-4 wins clean PR-AUC at 0.422 — just ahead of manual GBDT at 0.417 — with BSS plus 0.082 versus plus 0.087. Live TabPFN-Rel reaches 0.355 PR-AUC and plus 0.013 BSS, an honest negative result on this bar-keyed schema." |
| 1:12–1:24 | Leaky trap + calibration row: ECE single-table 0.019, manual+TabPFN-4 0.036, manual GBDT 0.046, TabPFN-Rel 0.087; leaky join ROC 0.823 vs 0.695 clean (+0.128) | "The leaky join inflates ROC-AUC by 0.128 and PR-AUC by 0.287 — a perfect illustration of the future-leakage trap, so it is excluded from the decision rule. Single-table has the best ECE at 0.019, while TabPFN-Rel live is badly calibrated at 0.087." |
| 1:24–1:30 | Takeaway card: "Live TabPFN-4 wins clean PR-AUC; leaky SQL join is a red TRAP" + repo URL + `OK — 0 findings` | "Takeaway: point-in-time joins and honest negative results belong in the same benchmark — live TabPFN-4 wins clean PR-AUC while the leaky join is exposed and rejected." |

## On-screen rules

- Label every result screen with **"LIVE HOSTED TABPFN-4 · TabPFN-REL LIVE RPI"**
  (and show `live_tabpfn_used: true`).
- Show only official `test`-split numbers; label the metric and split on screen.
- Charts shown must be the committed KC Terminal Card PNG (`results/rel_vs_flattened_gbdt.png`) or the interactive HTML (`results/rel_vs_flattened_gbdt.html`) — no Matplotlib screenshots.
- Disclose GEX proxies (no raw dealer-gamma/options-flow fields in the shared dataset) and that the Leaky-Naive-SQL-Join arm is a deliberately non-deployable negative control.
- Never show credentials, `.env` contents, raw cache paths, absolute local paths or environment files.

## Checklist

- [ ] 90 seconds or shorter, 1080p, readable chart labels
- [ ] Dataset facts match `README.md` and `shared/datasets/MANIFEST.json`
- [ ] Numbers match `results/metrics.json`: live TabPFN-4 PR-AUC 0.4223 / BSS +0.0815 / ECE 0.0363; manual GBDT PR-AUC 0.4174 / BSS +0.0870; live TabPFN-Rel PR-AUC 0.3545 / BSS +0.0133 / ECE 0.0871; leaky trap ROC-AUC 0.8234 vs 0.6953 clean (+0.1281), PR-AUC 0.7043 (+0.2869)
- [ ] Baseline, calibration metric (Brier/BSS/ECE), `results/rel_vs_flattened_gbdt.png` and leaky-trap exclusion shown
- [ ] Live-mode label, GEX proxy disclosure and leaky-control warning visible
- [ ] `python3 shared/security_scan.py --all` → `OK — 0 findings` before publishing
