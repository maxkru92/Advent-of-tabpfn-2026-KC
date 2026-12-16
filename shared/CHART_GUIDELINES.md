# KC Orderflow Terminal — Chart Guidelines (binding)

**Krupp Capital · Advent of TabPFN-4 2026**

These rules are **binding for every chart in this repository** — all current
and future doors (01, 03, 08, 10, 15, 17, 22, 24). Every plot, benchmark
chart and preview uses **Apache ECharts 5.6+** inside a **KC Terminal Card**
and is rendered through `shared/kc_echarts_renderer.py`. Matplotlib/Seaborn
charts are not allowed.

- Renderer: `shared/kc_echarts_renderer.py` → `render_kc_chart(...)`
- Theme (browser + Node, single source of truth for tokens):
  `shared/kc_echarts_theme.js`
- Vendored ECharts 5.6.0: `shared/vendor/echarts.min.js`
- Reference output: `shared/sample_kc_chart.png` (2× Retina, 1400×820 px) +
  `shared/sample_kc_chart.html` (interactive, KC tooltip)

---

## 1. Mandatory workflow

1. Build the ECharts `option` dict (series, axes, markLine, …) in Python.
2. Call `render_kc_chart(...)` from `shared/kc_echarts_renderer.py`.
3. Always pass `title`, `subtitle`, `takeaway`, `source`, `rows`, `metric`
   and both `out_png` and `out_html`.
4. Commit the **deterministic 2× Retina PNG** (for example 1400×820 px) and
   the **interactive HTML** (self-contained, tooltip
   `rgba(6,12,17,0.95)`) side by side in the door's `results/` folder.
5. Embed the PNG in the door `README.md` with a relative path such as
   `results/benchmark.png`; link the HTML next to it.

Never render a bare ECharts canvas, a default white ECharts theme, a
Matplotlib/Seaborn figure or a screenshot without the bottom legend/footer.

---

## 2. Card anatomy (enforced by the renderer)

1. **Top header** — chart title in uppercase with `letter-spacing: .08em`,
   metric subtitle below it, right-aligned brand label
   `KRUPP CAPITAL · ADVENT OF TABPFN-4`. A cyan accent line sits above the
   header.
2. **ECharts canvas** — exact Orderflow Terminal axes, grid, tooltip and
   markLine formatting (see section 4). No internal ECharts legend: the
   renderer removes `option["legend"]` and builds the bottom legend instead.
3. **Bottom legend + footer bar** directly under the chart —
   `border-top: 1px solid #16242e`, `background: #0e1820`:
   - colour swatches / line indicators for **all** series (including
     labelled threshold markLines),
   - one-sentence **Takeaway** (left),
   - provenance **`source · rows · metric`** (right).

The bottom legend is mandatory. A chart without it does not pass review.

---

## 3. Tokens

Single source of truth: `TOKENS` in `shared/kc_echarts_theme.js`
(`KCTheme.TOKENS` in the browser, parsed by the Python renderer).

| Token | Hex | Use |
| --- | --- | --- |
| Canvas | `#04080c` | Card/chart canvas |
| Panel | `#0a1218` | Axis/panel background |
| Panel 2 | `#0e1820` | Bottom legend/footer bar, elevated surfaces |
| Border | `#16242e` | Borders, footer divider, tooltip border |
| Text | `#c8d6dc` | Titles, primary text |
| Muted | `#5a7280` | Subtitles, provenance, axis labels |
| Cyan | `#00e5ff` | **TabPFN-4** (primary series) |
| Green | `#00ffbb` | **Gains / best / positive** |
| Red | `#ff0055` | **Baseline loss / tail risk / stress** |
| Gold | `#d4af37` | **Thresholds / cumulative** |
| Violet | `#8b5cf6` | Secondary model / feature group |
| Blue | `#3b82f6` | Secondary model / feature group |
| Amber | `#f59e0b` | Warning / secondary highlight |

Supporting tokens: `panel3 #0c161d`, `border2 #1d3340`, `faint #3a4a55`,
`grid #0f1a22`, `tooltipBg rgba(6,12,17,0.95)`.

### Colour semantics (binding)

- `#00e5ff` **cyan** → TabPFN-4 / the primary model or forecast series.
- `#00ffbb` **green** → gains, improvements, best model, positive deltas.
- `#ff0055` **red** → baseline loss, degradation, tail risk, stress regimes.
- `#d4af37` **gold** → thresholds, long-run means, regime lines and
  cumulative curves (dashed markLine by default).
- `#8b5cf6` / `#3b82f6` / `#f59e0b` → third-party models, feature groups,
  auxiliary series. Baselines that are neither gain nor loss use muted
  `#5a7280`.
- Do not use cyan for a baseline or green for a loss. Keep colours stable
  across all charts of a door.

### Ramps

Use the theme helpers instead of ad-hoc colours:

- `KCTheme.divergingRamp()` — red → panel → green for signed values
  (inversion, deltas, gain/loss heatmaps).
- `KCTheme.cyanRamp()` — monochrome cyan for unsigned magnitudes (volume,
  open interest, activity heatmaps).
- `KCTheme.surfaceCyanRamp()` — deep panel → cyan for surface plots.
- `KCTheme.ivRamp()` — cyan → gold for IV surfaces and their legend swatch.

Series without explicit `itemStyle`/`lineStyle` colours automatically take the
KC series palette `cyan → green → gold → red → violet → blue → amber` (applied
as the ECharts top-level `color`), so the canvas and the auto-derived bottom
legend always match.

Concrete series colours: `TOKENS["cyan"]`, `TOKENS["green"]`, `TOKENS["red"]`,
`TOKENS["gold"]`, … from `shared.kc_echarts_renderer.KC_TOKENS`.

---

## 4. Orderflow Terminal chart style

Applied automatically by `KCTheme.applyToOption(option)`:

- `animation: false`, `animationDuration: 0` (deterministic, desk-speed).
- Transparent chart background inside the `#04080c` card.
- Monospace axes and tooltips: `9px` axis labels, muted `#5a7280` text,
  `#0f1a22` split lines, `#16242e` axis lines, `#1d3340` ticks.
- Tooltip: `background: rgba(6,12,17,0.95)`, `border: 1px solid #16242e`,
  `9px` monospace text, cyan/gold series markers.
- Bars: `barMaxWidth` 7–10, fill alpha ≈ 0.55–0.62, solid fill on emphasis.
- Lines: width 1.6–2.0, `symbol: "none"` for dense time series, smooth only
  for sparse series.
- markLine thresholds: `silent: true`, `symbol: "none"`, dashed gold
  (`#d4af37`) 1.2 px, `9px` mono label (`insideEndTop` / `insideStartTop`),
  uppercase label text such as `LONG-RUN MEAN 17.9` or `FLIP`.
- Grid: `top` ≥ 26 when axis names are shown; at most two y-axes; dual axis
  both labelled (right axis tinted with its series colour).
- Dates: ISO (`YYYY-MM-DD` or `YYYY-MM`), no locale-specific formats.
- Number formats: fixed decimals per axis, thousand separators for counts.

---

## 5. Calling `render_kc_chart(...)`

```python
from shared.kc_echarts_renderer import KC_TOKENS, render_kc_chart

option = {
    "grid": {"left": 44, "right": 24, "top": 30, "bottom": 26},
    "xAxis": {"type": "category", "data": ["Baseline", "TabPFN-4"]},
    "yAxis": {"type": "value", "min": 0, "max": 1, "splitNumber": 4},
    "series": [
        {
            "name": "Logistic baseline",
            "type": "bar",
            "data": [0.50],
            "barMaxWidth": 9,
            "itemStyle": {"color": "rgba(90,114,128,0.72)"},
        },
        {
            "name": "TabPFN-4",
            "type": "bar",
            "data": [0.56],
            "barMaxWidth": 9,
            "itemStyle": {"color": "rgba(0,229,255,0.62)"},
        },
        {
            "name": "threshold marker",
            "type": "bar",  # marker-only carrier: empty data + markLine
            "data": [],
            "silent": True,
            "markLine": {
                "silent": True,
                "symbol": "none",
                "data": [
                    {
                        "yAxis": 0.50,
                        "lineStyle": {"color": KC_TOKENS["gold"], "type": "dashed", "width": 1.2},
                        "label": {"show": True, "formatter": "BREAKEVEN 0.50"},
                    }
                ],
            },
        },
    ],
}

result = render_kc_chart(
    option,
    title="Door 01 · ROC-AUC on official test split",
    subtitle="TabPFN-4 vs logistic baseline · chronological 70/15/15 split",
    takeaway="TabPFN-4 improves ROC-AUC by 6 points over the logistic baseline.",
    source="shared/datasets/door01_go_big.parquet",
    rows=16800,                       # formatted as "16,800 rows"
    metric="ROC-AUC (test)",
    out_png="door-01-go-big-tabpfn4/results/benchmark.png",
    out_html="door-01-go-big-tabpfn4/results/benchmark.html",
)
```

Signature:

```python
render_kc_chart(
    option, *,
    title, takeaway, source,
    subtitle="", rows=None, metric="",
    out_png=None, out_html=None,
    legend=None,
    width=700, height=410, png_scale=2,
)
```

- `title` — uppercase automatically, `letter-spacing: .08em`.
- `takeaway` — exactly one sentence with the core message.
- `source` — repo-relative dataset/path (never an absolute path or secret).
- `rows` — int (auto-formatted) or string such as `"4,164"`.
- `metric` — metric/unit description, appended to the provenance line.
- `out_png` / `out_html` — both required in submissions; passing only
  `out_html` skips the browser export.
- `width`, `height` — logical CSS pixels (default 700×410 → **1400×820 px**
  at `png_scale=2`). Use 700×410 for README charts.
- `legend` — explicit bottom legend, needed for custom/named series or when
  you want full control:

```python
legend = [
    {"name": "Baseline", "color": KC_TOKENS["muted"], "kind": "bar"},
    {"name": "TabPFN-4", "color": KC_TOKENS["cyan"], "kind": "bar"},
    {"name": "Threshold 0.50", "color": KC_TOKENS["gold"], "kind": "dash"},
]
```

Allowed `kind` values: `line`, `dash`, `area`, `bar`, `dot`, `band`.
When `legend` is omitted the renderer derives one item per named series plus
every labelled `markLine` threshold. Every visible series must appear in the
legend.

Exports are deterministic: no timestamps, no random IDs, sorted inputs, fixed
fonts. Re-rendering identical inputs yields byte-identical PNG and HTML.

---

## 6. Templates

- **Benchmark/model comparison:** bars per model, `#5a7280`/`#3b82f6`/`#8b5cf6`
  for non-TabPFN models, `#00e5ff` for TabPFN-4, `#00ffbb` for the best
  gain, gold dashed markLine for the baseline/threshold level; add delta
  labels or a second chart for calibration.
- **Temporal curve:** bar series (muted/cyan) plus a line overlay (green for
  the target metric, gold dashed for thresholds/long-run mean); dual axis
  only when units differ.
- **Calibration / reliability:** diagonal reference in gold dashed, TabPFN-4
  in cyan, baseline in muted/red, coverage/ECE annotated in subtitle.
- **Feature importance / sensitivity:** horizontal bars sorted descending;
  cyan for TabPFN-4-relevant features, violet/blue for feature groups, red
  for risk-increasing features, gold for the selection threshold.

---

## 7. Do / Don't

| Do | Don't |
| --- | --- |
| Render with `render_kc_chart(...)` | Use Matplotlib, Seaborn or plain ECharts HTML |
| Keep the bottom legend with all series | Rely on ECharts' internal legend |
| State one-sentence takeaway + provenance | Leave footer or source empty |
| Use the four semantic colours consistently | Use rainbow palettes or red for gains |
| Start bar axes at 0, label units and dates | Truncate bar axes or omit units |
| Commit PNG (2×) + HTML per chart | Commit screenshots or non-deterministic exports |
| Keep `results/*.png` under 2 MB | Commit raw data or outdated Matplotlib dumps |

---

## 8. Verification checklist

- [ ] `out_png` is a 2× Retina PNG (default 1400×820 px) and opens cleanly.
- [ ] `out_html` opens standalone and shows the KC tooltip `rgba(6,12,17,0.95)`.
- [ ] Top header shows uppercase title, metric subtitle and
      `KRUPP CAPITAL · ADVENT OF TABPFN-4`.
- [ ] Bottom bar has `border-top: 1px solid #16242e`, `background: #0e1820`,
      swatches for all series, takeaway and provenance.
- [ ] Colour semantics follow section 3.
- [ ] `python3 shared/security_scan.py` prints `OK — 0 findings`.
