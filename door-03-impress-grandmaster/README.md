# Door 03 — Impress the Grandmaster

| | |
| --- | --- |
| **Deadline** | 2026-12-24 (24 December 2026) |
| **Status** | Open — scaffold, detailed track brief pending |
| **Dataset** | To be linked here; shared datasets are usable in the meantime |
| **Task** | Open-format TabPFN-4 showcase |
| **Primary metrics** | Defined by the submission protocol (must include calibration and a naive baseline) |

## Objective

"Impress the Grandmaster" is the open-format door: build a standout, honest
TabPFN-4 workflow on a problem you care about — feature engineering, context
design, ensembling, speed, interpretability or a domain-specific pipeline.

This folder is an honest placeholder. The detailed track brief and any
official dataset have not been frozen yet; nothing here claims otherwise.

## What is already available

- Shared, anonymized benchmark datasets in [`shared/datasets/`](../shared/datasets/MANIFEST.json)
  (Doors 01, 08, 15) — usable if the track brief allows it.
- Shared plotting theme in [`shared/kc_plot_theme.py`](../shared/kc_plot_theme.py).
- Pre-commit security gate in [`shared/security_scan.py`](../shared/security_scan.py).

## Expected submission contract

```text
door-03-impress-grandmaster/
├── README.md
├── submission/            # reproducible code or notebook
└── results/               # metrics.json + benchmark.png
```

General rules that apply to every door:

1. Point-in-time features only; no look-ahead and no test-set tuning.
2. Publish metrics with a fixed seed and one naive baseline.
3. Use the KC dark-institutional theme for charts.
4. Run `python3 shared/security_scan.py` → `0 findings` before committing.
5. Never commit raw caches, `.env` files or credentials.

**Status note:** This door is reserved and scaffolded; the final brief, dataset
and scoring details will be added before the deadline.
