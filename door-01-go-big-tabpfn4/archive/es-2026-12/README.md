# Door 01 — archived ES result (2026-12)

This folder holds the earlier ES-based Door 01 submission unchanged: the
`shared/datasets/door01_go_big.parquet` context-scaling benchmark (ES RTH bars,
20 features, live TabPFN-4 `v4_default`) together with its code, tests, charts,
metrics, live cache, demo video and source documentation.

It is archived for provenance only and is **not** the current Door 01 result.
The current rebuild lives in `door-01-go-big-tabpfn4/` and uses public Binance
Vision Spot BTCUSDT + ETHUSDT 1-minute klines (CC BY-NC-SA 4.0).

- `results/metrics.json`, `results/metrics_offline_demo.json`, `results/live_cache.npz`, `results/live_cache_meta.json`
- `results/scaling_auc_vs_rows.{png,html}`, `results/tail_calibration_reliability.{png,html}`, `results/demo_video.mp4`
- `src/` — old pipeline scripts
- `tests/` — old pytest files (renamed `*.archived` so pytest does not collect them)
- `README_es.md`, `VIDEO_SCRIPT_es.md` — old documentation
- `docs/` — source documentation bundle supplied with the old ES result
