# shared/ — Data & Design Kit

Shared, secret-free helpers used by every door of the Advent of TabPFN-4 monorepo.

## Modules

| File | Purpose |
| --- | --- |
| `kc_plot_theme.py` | Matplotlib / optional Seaborn dark-institutional theme with the exact KC palette (`#04080C`, `#0A1218`, `#00E5FF`, `#00FFBB`, `#D4AF37`, `#FF0055`), plus `benchmark_bar_chart`, `benchmark_line_chart`, `save_figure`. |
| `extract_clean_datasets.py` | Read-only scan of local neighbour caches; exports clean, anonymized, self-contained Parquet datasets (zstd, < 60 MB each) for Doors 01, 08 and 15; writes `datasets/MANIFEST.json`. Includes deterministic synthetic fallback. |
| `security_scan.py` | Regex pre-commit gate: blocks real API keys, OAuth/bearer tokens, passwords, private keys, internal IPs and files > 85 MB. |

## Palette

| Token | Hex | Use |
| --- | --- | --- |
| Background | `#04080C` | Figure canvas |
| Panel | `#0A1218` | Axes background |
| Cyan | `#00E5FF` | Primary series / highlight |
| Mint | `#00FFBB` | Positive / secondary series |
| Gold | `#D4AF37` | Baseline / tertiary series |
| Crimson | `#FF0055` | Stress / negative / risk series |

## Commands

```bash
python3 shared/extract_clean_datasets.py                # rebuild datasets + manifest
python3 shared/extract_clean_datasets.py --force-fallback  # exercise deterministic fallback
python3 shared/security_scan.py                         # must print 0 findings
python3 shared/kc_plot_theme.py                         # regenerate assets/kc_theme_preview.png
```

## Datasets

All curated datasets live in `shared/datasets/`; provenance, row counts, target
definitions, missingness and SHA-256 checksums are recorded in
`shared/datasets/MANIFEST.json`. No raw caches, account data, absolute paths or
credentials are exported.
