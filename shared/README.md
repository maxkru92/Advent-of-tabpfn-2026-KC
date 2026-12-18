# shared/ — Data & Design Kit

Shared, secret-free helpers used by every door of the Advent of TabPFN-4 monorepo.

## Modules

| File | Purpose |
| --- | --- |
| `kc_echarts_renderer.py` | KC Orderflow Terminal renderer: `render_kc_chart(...)` embeds any ECharts 5.6+ option in a KC Terminal Card (top header, canvas, mandatory bottom legend + takeaway + provenance) and exports a deterministic 2× Retina PNG plus interactive HTML (tooltip `rgba(6,12,17,0.95)`). |
| `kc_echarts_theme.js` | KC Orderflow Terminal ECharts theme (UMD: `window.KCTheme` / `module.exports`). Tokens, color ramps (`divergingRamp`, `cyanRamp`, `surfaceCyanRamp`, `ivRamp`), axis/tooltip/markLine styling and formatters; `TOKENS` is the single source of truth parsed by the Python renderer. |
| `CHART_GUIDELINES.md` | Binding chart specification for all coding agents: call signature, bottom-legend rule, color semantics (`#00e5ff` TabPFN-4, `#00ffbb` gains/best, `#ff0055` baseline loss/tail risk, `#d4af37` thresholds/cumulative), do/don't checklist. |
| `DOOR_PROMPT_TEMPLATE.md` | Copy-paste prompt template for opening upcoming doors (17, 22, 24 December), bound to `../shared/kc_echarts_renderer.py`, `../shared/CHART_GUIDELINES.md` and `../shared/security_scan.py`. |
| `extract_clean_datasets.py` | Read-only scan of local neighbour caches; exports clean, anonymized, self-contained Parquet datasets (zstd, < 60 MB each) for Doors 01, 08 and 15; writes `datasets/MANIFEST.json`. Includes deterministic synthetic fallback. |
| `tts_voice.py` | Shared neural voice-over synthesis for demo videos: local Kokoro-82M TTS via `kokoro-onnx` (default voice `af_heart`, speed 1.1, natural pace, 48 kHz mono WAV clips). Applies pronunciation normalization before synthesis (e.g. `PR-AUC` → `P R A U C`, `ROC-AUC` → `R O C A U C`, `HistGB` → `Hist G B`, `TabPFN` → `Tab P F N`, `Brier` → `Bryer`, `recency` → `reesency`, `v4_default` → `vee four default`, `us10y` → `U S ten-year`, `gitignored` → `git ignored`, `env file` → `E N V file`, `accel-neg` → `negative acceleration`, `bar-keyed` → `bar keyed`). The ~350 MB model files download once to `~/.cache/kokoro-onnx` (or `$KOKORO_CACHE_DIR`) and are verified by exact size and SHA-256. |
| `demo_video.py` | Shared demo-video pipeline and KC Terminal scene kit: shared door CLI (`run_video_cli`), timeline assembly, Playwright scene screenshots, ffmpeg H.264/AAC encoding + ffprobe checks, optional `hex transcribe` transcript check when `hex` is on PATH (`--strict-hex` exits with code 2 on missing expected terms or an unavailable check), and shared CSS/HTML helpers (`scene_section`, `deck_html`, `metric_cards`, `info_cards`, `closing_block`). |
| `security_scan.py` | Regex pre-commit gate: blocks real API keys, OAuth/bearer tokens, passwords, private keys, internal IPs and files > 85 MB. Also runs in CI on every push/PR to `main`. |
| `vendor/echarts.min.js` | Vendored Apache ECharts 5.6.0 (Apache-2.0, SHA-256 in `vendor/README.md`); inlined into exported HTML so charts work offline. |
| `sample_kc_chart.png` / `sample_kc_chart.html` | Reference KC Terminal Card rendered from the real Door 15 dataset (`shared/datasets/door15_rel_vol_regime.parquet`). |
| `datasets/` | Curated Parquet datasets + `MANIFEST.json` (provenance, schemas, checksums). |

## Palette & semantics

| Token | Hex | Use |
| --- | --- | --- |
| Canvas | `#04080c` | Card/chart canvas |
| Panel | `#0a1218` | Axis/panel background |
| Panel 2 | `#0e1820` | Bottom legend/footer bar |
| Border | `#16242e` | Borders, footer divider, tooltip border |
| Text | `#c8d6dc` | Titles, primary text |
| Muted | `#5a7280` | Subtitles, provenance, axis labels |
| Cyan | `#00e5ff` | TabPFN-4 / primary series |
| Green | `#00ffbb` | Gains / best / positive |
| Red | `#ff0055` | Baseline loss / tail risk / stress |
| Gold | `#d4af37` | Thresholds / cumulative |
| Violet | `#8b5cf6` | Secondary model |
| Blue | `#3b82f6` | Secondary model |
| Amber | `#f59e0b` | Warning / highlight |

## Commands

```bash
python3 shared/kc_echarts_renderer.py                   # regenerate sample_kc_chart.png + .html
python3 shared/kc_echarts_renderer.py --html-only       # skip PNG (no browser required)
python3 shared/extract_clean_datasets.py                # rebuild datasets + manifest
python3 shared/extract_clean_datasets.py --force-fallback  # exercise deterministic fallback
python3 shared/security_scan.py                         # must print 0 findings
```

PNG export uses Playwright (`pip install playwright && playwright install chromium`);
an installed Google Chrome is detected automatically. The old Matplotlib/Seaborn
theme has been removed — all charts use ECharts via `render_kc_chart(...)`.
See `CHART_GUIDELINES.md` for the binding specification and a complete call
example.

## Datasets

All curated datasets live in `shared/datasets/`; provenance, row counts, target
definitions, missingness and SHA-256 checksums are recorded in
`shared/datasets/MANIFEST.json`. No raw caches, account data, absolute paths or
credentials are exported.
