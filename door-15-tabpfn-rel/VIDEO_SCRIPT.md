# Door 15 — Video Script (90 seconds)

**Krupp Capital · Advent of TabPFN-4 2026**

| | |
| --- | --- |
| **Door** | 15 — TabPFN REL (relational benchmark) |
| **Target length** | 90 seconds (hard cap 120) |
| **Format** | Screen recording (16:9, 1080p) + voice-over |
| **Assets** | `results/rel_vs_flattened_gbdt.png`, `results/rel_vs_flattened_gbdt.html`, `results/metrics.json`, `README.md` |

> All numbers below are from the **offline-demo** run
> (`results/metrics.json`, `execution_mode = "offline_demo"`): the TabPFN-Rel
> arm is a seeded sklearn HistGradientBoosting surrogate on the auto-joined
> relational frame, not a live TabPFN API call. Say "offline demo" on screen.

## Scene plan

| Time | Visual | Voice-over |
| --- | --- | --- |
| 0:00–0:08 | Title card: Door 15 — TabPFN REL · `Krupp Capital · Advent of TabPFN-4 2026` | "A forecast is only as good as its confidence — and a relational pipeline is only as good as its glue code." |
| 0:08–0:20 | Dataset card: `door15_rel_vol_regime.parquet` — 4,164 hourly rows, 21 features, 601 sessions, splits 2,915 / 625 / 624 | "Door 15 gives us 4,164 hourly volatility-regime rows with 21 features on the official chronological 70/15/15 split." |
| 0:20–0:38 | Relational schema diagram: 4 tables — `market_sessions` (601 rows, PK `session_id`), `es_hourly_bars` (4,164, PK + FK), `vix_term_structure` (4,164), `gex_microstructure` (4,164, PIT proxies) | "We decompose the panel into four linked tables — sessions, ES bars, VIX term structure, and a GEX proxy table — because the shared dataset has no raw dealer gamma; the proxies are disclosed." |
| 0:38–0:54 | Pipeline / code walkthrough: generic PK/FK auto-join (`relational_loader.py`) vs manual merges + 18 handcrafted features (`manual_flattening.py`) | "The TabPFN-Rel arm auto-joins the four tables through declared keys with 7 lines of glue code; the manual baseline needs 168 lines and 18 handcrafted features." |
| 0:54–1:12 | Result chart `results/rel_vs_flattened_gbdt.png` (KC Terminal Card: grouped PR-AUC / BSS bars, violet LOC line, gold NO-SKILL threshold, bottom legend) | "On the official test split in offline-demo mode, manual flattening plus GBDT wins PR-AUC at 0.417 and BSS plus 0.087; the TabPFN-Rel surrogate reaches 0.408 and plus 0.069 with 7 glue LOC versus 168." |
| 1:12–1:24 | Calibration row: ECE single-table 0.019, manual 0.046, relational 0.040; honest failure-mode slide: proxy GEX, star-schema joins, mock-live path | "Calibration is mixed: manual GBDT has the best ranking but worse ECE at 0.046; the relational surrogate sits at 0.040, and deep temporal joins with fan-out remain a limitation." |
| 1:24–1:30 | Takeaway card: "Relational auto-join: close PR-AUC at 4% of the glue code — offline demo" + repo URL + `OK — 0 findings` | "Takeaway: relational auto-join gets close with a fraction of the glue code — and the live TabPFN path is one flag away." |

## On-screen rules

- Label every result screen with **"OFFLINE-DEMO MODE — sklearn surrogate for TabPFN-Rel"**.
- Show only official `test`-split numbers; label the metric and split on screen.
- Charts shown must be the committed KC Terminal Card PNG (`results/rel_vs_flattened_gbdt.png`) or the interactive HTML (`results/rel_vs_flattened_gbdt.html`) — no Matplotlib screenshots.
- Disclose GEX proxies: no raw dealer-gamma/options-flow fields in the shared dataset.
- Never show credentials, raw cache paths, absolute local paths or environment files.

## Checklist

- [ ] 90 seconds or shorter, 1080p, readable chart labels
- [ ] Dataset facts match `README.md` and `shared/datasets/MANIFEST.json`
- [ ] Numbers match `results/metrics.json`: PR-AUC 0.4174 manual vs 0.4082 relational; BSS +0.0870 vs +0.0686; glue LOC 168 vs 7
- [ ] Baseline, calibration metric (Brier/BSS/ECE) and `results/rel_vs_flattened_gbdt.png` shown
- [ ] Offline-demo label and GEX proxy disclosure visible
- [ ] `python3 shared/security_scan.py` → `OK — 0 findings` before publishing
