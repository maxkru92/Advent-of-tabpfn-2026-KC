#!/usr/bin/env python3
"""KC Orderflow Terminal ECharts renderer for the Advent of TabPFN-4 monorepo.

Every chart is embedded in a KC Terminal Card:

    +--------------------------------------------------------------+
    | TITLE (UPPERCASE, .08em)                 KRUPP CAPITAL · ... |
    | metric subtitle                                              |
    +--------------------------------------------------------------+
    |  Apache ECharts canvas (KC tokens, mono 9px axes, no anim)   |
    +--------------------------------------------------------------+
    | [swatch] series A   [swatch] series B   [swatch] threshold  |
    | TAKEAWAY                                     SOURCE · rows   |
    | one-sentence core message                    source · rows · metric |
    +--------------------------------------------------------------+

Public API::

    from shared.kc_echarts_renderer import render_kc_chart

    render_kc_chart(
        option=echarts_option,          # plain dict (ECharts 5.6 option)
        title="Door 01 · Go Big ROC-AUC",
        subtitle="ES RTH minute panel · 20 PIT features",
        takeaway="TabPFN-4 leads the baseline while staying calibrated.",
        source="shared/datasets/door01_go_big.parquet",
        rows=107969,
        metric="ROC-AUC · test split",
        out_png="door-01-go-big-tabpfn4/results/benchmark.png",
        out_html="door-01-go-big-tabpfn4/results/benchmark.html",
    )

The renderer writes a deterministic 2x Retina PNG (default 1400x820 px) and an
interactive self-contained HTML file (ECharts 5.6.0 inlined, KC tooltip
rgba(6,12,17,0.95)). Tokens come from ``shared/kc_echarts_theme.js``.
"""
from __future__ import annotations

import argparse
import copy
import html as html_lib
import json
import math
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

SHARED_DIR = Path(__file__).resolve().parent
THEME_JS_PATH = SHARED_DIR / "kc_echarts_theme.js"
ECHARTS_JS_PATH = SHARED_DIR / "vendor" / "echarts.min.js"
BRAND_TEXT = "KRUPP CAPITAL · ADVENT OF TABPFN-4"
DEFAULT_WIDTH = 700
DEFAULT_HEIGHT = 410
DEFAULT_SCALE = 2

_TOKEN_BLOCK_RX = re.compile(r"var TOKENS = Object\.freeze\(\{(?P<body>.*?)\}\)", re.DOTALL)
_TOKEN_PAIR_RX = re.compile(r"(\w+):\s*(['\"])(.*?)\2")
_REQUIRED_TOKENS = (
    "bg",
    "panel",
    "panel2",
    "border",
    "text",
    "muted",
    "cyan",
    "green",
    "red",
    "gold",
    "violet",
    "blue",
    "amber",
    "mono",
    "sans",
    "tooltipBg",
)
_VALID_LEGEND_KINDS = {"line", "dash", "area", "bar", "dot", "band"}
_PALETTE_KEYS = ("cyan", "green", "gold", "red", "violet", "blue", "amber")


def load_kc_tokens() -> Dict[str, str]:
    """Parse the binding TOKENS block from shared/kc_echarts_theme.js."""
    source = THEME_JS_PATH.read_text(encoding="utf-8")
    block = _TOKEN_BLOCK_RX.search(source)
    if not block:
        raise RuntimeError("Could not locate TOKENS block in %s" % THEME_JS_PATH.name)
    tokens = {name: value for name, _quote, value in _TOKEN_PAIR_RX.findall(block.group("body"))}
    missing = [name for name in _REQUIRED_TOKENS if name not in tokens]
    if missing:
        raise RuntimeError("Missing KC tokens in theme JS: %s" % ", ".join(missing))
    return tokens


KC_TOKENS: Dict[str, str] = load_kc_tokens()


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _esc(value: Any) -> str:
    return html_lib.escape(str(value), quote=True)


def _hex_to_rgb(color: str) -> Optional[Tuple[int, int, int]]:
    match = re.fullmatch(r"#?([0-9a-fA-F]{6})", str(color).strip())
    if not match:
        return None
    raw = int(match.group(1), 16)
    return ((raw >> 16) & 255, (raw >> 8) & 255, raw & 255)


def _hex_rgba(color: str, alpha: float) -> str:
    rgb = _hex_to_rgb(color)
    if rgb is None:
        return color
    return "rgba(%d,%d,%d,%.3g)" % (rgb[0], rgb[1], rgb[2], max(0.0, min(1.0, alpha)))


def _jsonable(value: Any) -> Any:
    """Convert Python / NumPy / pandas values into strict JSON-safe structures."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    if hasattr(value, "item"):
        return _jsonable(value.item())
    return str(value)


def _series_color(
    series: Dict[str, Any],
    tokens: Dict[str, str],
    index: int,
    palette: Optional[Sequence[str]] = None,
) -> str:
    for key in ("lineStyle", "itemStyle"):
        block = series.get(key)
        if isinstance(block, dict) and isinstance(block.get("color"), str):
            return block["color"]
    data = series.get("data")
    if isinstance(data, list) and data:
        first = data[0]
        if isinstance(first, dict):
            item_style = first.get("itemStyle")
            if isinstance(item_style, dict) and isinstance(item_style.get("color"), str):
                return item_style["color"]
    for key in ("color", "itemStyle", "lineStyle"):
        value = series.get(key)
        if isinstance(value, str):
            return value
    if palette:
        candidate = palette[index % len(palette)]
        if isinstance(candidate, str):
            return candidate
    return tokens[_PALETTE_KEYS[index % len(_PALETTE_KEYS)]]


def _legend_kind(series: Dict[str, Any]) -> str:
    series_type = series.get("type", "line")
    if series_type == "bar":
        return "bar"
    if series_type in ("scatter", "effectScatter", "pie"):
        return "dot"
    if series_type == "line":
        if isinstance(series.get("areaStyle"), dict):
            return "area"
        line_style = series.get("lineStyle") if isinstance(series.get("lineStyle"), dict) else {}
        if line_style.get("type") in ("dashed", "dotted"):
            return "dash"
        return "line"
    return "line"


def _required_legend_items(
    option: Dict[str, Any],
    tokens: Dict[str, str],
    palette: Optional[Sequence[str]] = None,
) -> List[Dict[str, str]]:
    """Legend entries a chart must show: named series + labelled markLines."""
    items: List[Dict[str, str]] = []
    seen = set()
    for index, series in enumerate(option.get("series") or []):
        if not isinstance(series, dict):
            continue
        name = series.get("name")
        if not name or str(name) in seen:
            continue
        if series.get("type") == "custom" and series.get("silent"):
            continue
        # Marker-only carrier series (empty data + markLine) contribute their
        # labelled thresholds below, not a phantom series swatch.
        marker_data = series.get("data")
        carries_only_markline = isinstance(series.get("markLine"), dict) and (
            marker_data is None or (isinstance(marker_data, (list, tuple, dict)) and len(marker_data) == 0)
        )
        if carries_only_markline:
            continue
        seen.add(str(name))
        items.append(
            {
                "name": str(name),
                "color": _series_color(series, tokens, index, palette),
                "kind": _legend_kind(series),
            }
        )
    # Add labelled markLine thresholds (for example SPOT / zero-gamma / regime thresholds).
    for series in option.get("series") or []:
        if not isinstance(series, dict):
            continue
        mark_line = series.get("markLine")
        if not isinstance(mark_line, dict):
            continue
        for entry in mark_line.get("data") or []:
            if not isinstance(entry, dict):
                continue
            label = entry.get("label") if isinstance(entry.get("label"), dict) else {}
            text = label.get("formatter") if isinstance(label.get("formatter"), str) else ""
            if not text or text in seen:
                continue
            line_style = entry.get("lineStyle") if isinstance(entry.get("lineStyle"), dict) else {}
            color = line_style.get("color") or label.get("color") or tokens["gold"]
            seen.add(text)
            items.append({"name": text, "color": str(color), "kind": "dash"})
    return items


def _normalize_legend(
    option: Dict[str, Any],
    tokens: Dict[str, str],
    legend: Optional[Sequence[Dict[str, Any]]],
) -> List[Dict[str, str]]:
    palette = option.get("color")
    if not isinstance(palette, list) or not palette or not all(isinstance(c, str) for c in palette):
        palette = None
    required = _required_legend_items(option, tokens, palette)

    if legend is None:
        items = list(required)
    else:
        items = []
        names = set()
        for item in legend:
            if isinstance(item, str):
                name, color, kind = item, tokens["cyan"], "line"
            elif isinstance(item, dict):
                name = str(item.get("name", "")).strip()
                color = str(item.get("color", tokens["cyan"]))
                kind = str(item.get("kind", "line")).lower()
            else:
                raise TypeError("legend items must be strings or dicts, got %r" % type(item))
            if not name:
                raise ValueError("legend item needs a non-empty 'name'")
            if kind not in _VALID_LEGEND_KINDS:
                raise ValueError("legend kind must be one of %s, got %r" % (sorted(_VALID_LEGEND_KINDS), kind))
            if name in names:
                raise ValueError("Duplicate legend item name: %r" % name)
            names.add(name)
            items.append({"name": name, "color": color, "kind": kind})
        if len(items) < len(required):
            missing = ", ".join(req["name"] for req in required)
            raise ValueError(
                "Explicit legend has %d item(s) but the chart defines %d series/threshold(s) (%s). "
                "Include a swatch for every series or omit legend= to auto-derive it."
                % (len(items), len(required), missing)
            )
    if not items:
        raise ValueError("No legend items found. Name at least one series or pass legend=[...].")
    return items


def _swatch_svg(kind: str, color: str) -> str:
    stroke = _esc(color)
    fill = _esc(_hex_rgba(color, 0.24))
    if kind == "bar":
        inner = '<rect x="4" y="1" width="8" height="8" rx="1" fill="%s"/>' % stroke
    elif kind == "dot":
        inner = '<circle cx="8" cy="5" r="3" fill="%s"/>' % stroke
    elif kind == "dash":
        inner = '<line x1="1" y1="5" x2="15" y2="5" stroke="%s" stroke-width="1.8" stroke-dasharray="4 3"/>' % stroke
    elif kind == "area":
        inner = (
            '<rect x="1" y="4" width="14" height="5" fill="%s"/>'
            '<line x1="1" y1="4.5" x2="15" y2="4.5" stroke="%s" stroke-width="1.8"/>'
        ) % (fill, stroke)
    elif kind == "band":
        inner = '<rect x="1" y="1.5" width="14" height="7" rx="1" fill="%s" stroke="%s" stroke-width="1"/>' % (fill, stroke)
    else:
        inner = '<line x1="1" y1="5" x2="15" y2="5" stroke="%s" stroke-width="2"/>' % stroke
    return '<svg class="kc-swatch" width="16" height="10" viewBox="0 0 16 10" aria-hidden="true">%s</svg>' % inner


def _legend_html(items: Sequence[Dict[str, str]]) -> str:
    parts = []
    for item in items:
        parts.append(
            '<span class="kc-legend-item">%s<span class="kc-legend-label">%s</span></span>'
            % (_swatch_svg(item["kind"], item["color"]), _esc(item["name"]))
        )
    return "".join(parts)


def _card_css(tokens: Dict[str, str], width: int, height: int) -> str:
    css_vars = "\n".join("  --kc-%s: %s;" % (key, value) for key, value in tokens.items())
    return """
:root {
%s
}
*, *::before, *::after { box-sizing: border-box; }
html, body { margin: 0; padding: 0; background: var(--kc-bg); }
body {
  min-height: 100vh;
  display: flex;
  justify-content: center;
  align-items: flex-start;
  padding: 20px;
  color: var(--kc-text);
  font-family: var(--kc-sans);
  -webkit-font-smoothing: antialiased;
  text-rendering: optimizeLegibility;
}
.kc-card {
  width: %dpx;
  height: %dpx;
  flex: 0 0 auto;
  display: flex;
  flex-direction: column;
  overflow: hidden;
  position: relative;
  background: var(--kc-bg);
  border: 1px solid var(--kc-border);
}
.kc-header {
  flex: 0 0 auto;
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 14px;
  padding: 11px 14px 9px;
  border-bottom: 1px solid var(--kc-border);
  background: var(--kc-bg);
}
.kc-header-left { min-width: 0; flex: 1 1 auto; }
.kc-title {
  margin: 0;
  font-family: var(--kc-sans);
  font-size: 12px;
  line-height: 1.25;
  font-weight: 700;
  letter-spacing: .08em;
  text-transform: uppercase;
  color: var(--kc-text);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.kc-subtitle {
  margin: 4px 0 0;
  font-family: var(--kc-mono);
  font-size: 8.5px;
  line-height: 1.3;
  letter-spacing: .03em;
  color: var(--kc-muted);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.kc-brand {
  flex: 0 0 auto;
  display: flex;
  align-items: center;
  gap: 6px;
  padding-top: 2px;
  font-family: var(--kc-mono);
  font-size: 7.5px;
  line-height: 1.3;
  font-weight: 600;
  letter-spacing: .12em;
  color: var(--kc-muted);
  white-space: nowrap;
}
.kc-brand-dot {
  width: 5px;
  height: 5px;
  border-radius: 50%%;
  background: var(--kc-cyan);
  box-shadow: 0 0 6px var(--kc-cyan);
}
.kc-chart-wrap {
  position: relative;
  flex: 1 1 auto;
  min-height: 0;
  background: var(--kc-bg);
}
.kc-chart {
  position: absolute;
  left: 10px;
  right: 10px;
  top: 2px;
  bottom: 0;
}
.kc-bottom {
  flex: 0 0 auto;
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 7px 14px 9px;
  border-top: 1px solid var(--kc-border);
  background: var(--kc-panel2);
}
.kc-legend {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 4px 14px;
  min-height: 11px;
}
.kc-legend-item {
  display: inline-flex;
  align-items: center;
  gap: 5px;
}
.kc-swatch { flex: 0 0 auto; display: block; }
.kc-legend-label {
  font-family: var(--kc-mono);
  font-size: 8.5px;
  line-height: 1;
  letter-spacing: .02em;
  color: var(--kc-text);
  opacity: .82;
  white-space: nowrap;
}
.kc-footer {
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  gap: 16px;
  padding-top: 5px;
  border-top: 1px dashed var(--kc-border);
}
.kc-micro {
  display: block;
  margin-bottom: 3px;
  font-family: var(--kc-mono);
  font-size: 6.5px;
  line-height: 1;
  font-weight: 600;
  letter-spacing: .14em;
  text-transform: uppercase;
  color: var(--kc-muted);
}
.kc-takeaway { flex: 1 1 auto; min-width: 0; }
.kc-takeaway p {
  margin: 0;
  font-family: var(--kc-sans);
  font-size: 9.5px;
  line-height: 1.35;
  color: var(--kc-text);
}
.kc-provenance {
  flex: 0 0 auto;
  max-width: 250px;
  padding-left: 12px;
  border-left: 1px solid var(--kc-border);
  text-align: right;
}
.kc-provenance p {
  margin: 0;
  font-family: var(--kc-mono);
  font-size: 7.5px;
  line-height: 1.35;
  letter-spacing: .01em;
  color: var(--kc-muted);
  white-space: normal;
  word-break: break-word;
}
""" % (css_vars, int(width), int(height))


def _safe_inline_script(source: str) -> str:
    return source.replace("</script", "<\\/script").replace("</SCRIPT", "<\\/SCRIPT")


def _build_card_html(
    *,
    option: Dict[str, Any],
    tokens: Dict[str, str],
    title: str,
    subtitle: str,
    takeaway: str,
    provenance: str,
    legend_items: Sequence[Dict[str, str]],
    width: int,
    height: int,
) -> str:
    echarts_js = _safe_inline_script(ECHARTS_JS_PATH.read_text(encoding="utf-8"))
    theme_js = _safe_inline_script(THEME_JS_PATH.read_text(encoding="utf-8"))
    option_json = json.dumps(_jsonable(option), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    option_json = option_json.replace("</", "<\\/")
    css = _card_css(tokens, width, height)
    title_html = _esc(title)
    subtitle_html = _esc(subtitle)
    legend_html = _legend_html(legend_items)
    init_script = (
        "(function () {\n"
        "  var payload = %s;\n"
        "  var option = window.KCTheme.applyToOption(payload, window.KCTheme.TOKENS);\n"
        "  var el = document.getElementById('kc-chart');\n"
        "  var chart = window.echarts.init(el, null, { renderer: 'canvas' });\n"
        "  chart.setOption(option, true);\n"
        "  window.addEventListener('resize', function () { chart.resize(); });\n"
        "  document.documentElement.setAttribute('data-kc-chart', 'ready');\n"
        "  window.__KC_CHART_READY__ = true;\n"
        "})();\n"
    ) % option_json
    return (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        "<title>%s · KC Chart</title>\n"
        "<style>%s</style>\n"
        "</head>\n"
        "<body>\n"
        '<main class="kc-card" data-kc-brand="%s">\n'
        '  <header class="kc-header">\n'
        '    <div class="kc-header-left">\n'
        '      <h1 class="kc-title">%s</h1>\n'
        '      <p class="kc-subtitle">%s</p>\n'
        "    </div>\n"
        '    <div class="kc-brand"><span class="kc-brand-dot"></span>%s</div>\n'
        "  </header>\n"
        '  <section class="kc-chart-wrap"><div id="kc-chart" class="kc-chart" role="img" aria-label="%s"></div></section>\n'
        '  <footer class="kc-bottom">\n'
        '    <div class="kc-legend" aria-label="Series legend">%s</div>\n'
        '    <div class="kc-footer">\n'
        '      <div class="kc-takeaway"><span class="kc-micro">Takeaway</span><p>%s</p></div>\n'
        '      <div class="kc-provenance"><span class="kc-micro">Source</span><p>%s</p></div>\n'
        "    </div>\n"
        "  </footer>\n"
        "</main>\n"
        "<script>%s</script>\n"
        "<script>%s</script>\n"
        "<script>%s</script>\n"
        "</body>\n"
        "</html>\n"
    ) % (
        title_html,
        css,
        _esc(BRAND_TEXT),
        title_html,
        subtitle_html,
        _esc(BRAND_TEXT),
        title_html,
        legend_html,
        _esc(takeaway),
        _esc(provenance),
        echarts_js,
        theme_js,
        init_script,
    )


# ---------------------------------------------------------------------------
# Retina PNG export (headless Chrome/Chromium via Playwright)
# ---------------------------------------------------------------------------

_BROWSER_MODE: Optional[str] = None


def _launch_browser(playwright: Any) -> Any:
    """Launch Chrome/Chromium headless; reuse the working mode across calls."""
    global _BROWSER_MODE
    modes = [_BROWSER_MODE] if _BROWSER_MODE else ["chrome", "default", "chromium"]
    last_error: Optional[Exception] = None
    for mode in modes:
        kwargs: Dict[str, Any] = {}
        if mode == "chrome":
            kwargs["channel"] = "chrome"
        elif mode == "chromium":
            kwargs["channel"] = "chromium"
        try:
            browser = playwright.chromium.launch(
                headless=True,
                args=["--force-color-profile=srgb", "--font-render-hinting=none", "--hide-scrollbars"],
                **kwargs,
            )
            _BROWSER_MODE = mode
            return browser
        except Exception as exc:  # pragma: no cover - depends on local browsers
            last_error = exc
            _BROWSER_MODE = None
    raise RuntimeError(
        "No Chrome/Chromium browser available for PNG export. Install one with "
        "`pip install playwright && playwright install chromium` (or install Google Chrome), "
        "or export only HTML via out_html."
    ) from last_error


def _png_dimensions(path: Path) -> Tuple[int, int]:
    with path.open("rb") as handle:
        header = handle.read(24)
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError("Invalid PNG produced: %s" % path)
    return struct.unpack(">II", header[16:24])


def _render_png(html_text: str, out_png: Path, width: int, height: int, scale: int) -> Tuple[int, int]:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "PNG export needs Playwright. Install with `pip install playwright && playwright install chromium` "
            "(Google Chrome is also detected automatically), or pass only out_html."
        ) from exc

    expected = (int(width) * int(scale), int(height) * int(scale))
    with sync_playwright() as playwright:
        browser = _launch_browser(playwright)
        try:
            context = browser.new_context(
                viewport={"width": int(width) + 48, "height": int(height) + 48},
                device_scale_factor=int(scale),
            )
            page = context.new_page()
            page.set_content(html_text, wait_until="load")
            page.wait_for_function("window.__KC_CHART_READY__ === true", timeout=20000)
            page.evaluate("() => document.fonts.ready.then(() => true)")
            page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
            page.locator(".kc-card").screenshot(path=str(out_png), type="png")
            context.close()
        finally:
            browser.close()

    actual = _png_dimensions(out_png)
    if actual != expected:
        raise RuntimeError("PNG size mismatch: expected %dx%d, got %dx%d" % (expected + actual))
    return actual


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def render_kc_chart(
    option: Dict[str, Any],
    *,
    title: str,
    takeaway: str,
    source: str,
    subtitle: str = "",
    rows: Optional[Union[int, str]] = None,
    metric: str = "",
    out_png: Optional[Union[str, Path]] = None,
    out_html: Optional[Union[str, Path]] = None,
    legend: Optional[Sequence[Dict[str, Any]]] = None,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    png_scale: int = DEFAULT_SCALE,
) -> Dict[str, Any]:
    """Render an ECharts option into a KC Terminal Card (PNG + interactive HTML).

    Parameters
    ----------
    option:
        ECharts 5.6+ option dict (series, axes, tooltip, markLine, ...). Theme
        defaults (KC tokens, mono 9px axes, animation off, tooltip
        rgba(6,12,17,0.95)) are merged by ``shared/kc_echarts_theme.js``.
    title:
        Card title; rendered uppercase with letter-spacing .08em.
    takeaway:
        One-sentence core message shown in the bottom footer bar.
    source:
        Data provenance shown right-aligned in the footer.
    subtitle:
        Metric subtitle under the title (optional).
    rows:
        Row count; integers are formatted with thousands separators.
    metric:
        Metric / unit description appended to the provenance line.
    out_png / out_html:
        Output paths. PNG is 2x scale by default (700x410 CSS -> 1400x820 px).
        Passing only ``out_html`` skips the browser and writes HTML only.
    legend:
        Explicit bottom-legend items ``[{"name", "color", "kind"}]`` with
        kind in line | dash | area | bar | dot | band. When omitted, items are
        derived from named series (plus labelled markLine thresholds).
    width, height:
        Logical card size in CSS pixels (default 700 x 410).
    png_scale:
        Device pixel ratio for the PNG export (default 2 = Retina).

    Returns
    -------
    dict with ``png_path``, ``html_path``, ``width_px``, ``height_px``,
    ``title``, ``provenance`` and ``legend_items``.
    """
    if not isinstance(option, dict):
        raise TypeError("option must be an ECharts option dict")
    if not str(title).strip():
        raise ValueError("title is required")
    if not str(takeaway).strip():
        raise ValueError("takeaway is required (one-sentence core message)")
    if not str(source).strip():
        raise ValueError("source is required (data provenance)")
    if out_png is None and out_html is None:
        raise ValueError("Provide out_png and/or out_html")
    if int(width) < 320 or int(height) < 240:
        raise ValueError("Card size must be at least 320x240 CSS pixels")
    if int(png_scale) < 1:
        raise ValueError("png_scale must be >= 1")

    tokens = KC_TOKENS
    clean_option = _jsonable(copy.deepcopy(option))
    if not isinstance(clean_option, dict):
        raise TypeError("option must serialize to a JSON object")
    series = clean_option.get("series")
    if not isinstance(series, list) or not series:
        raise ValueError("option['series'] must be a non-empty list")
    # The bottom DOM legend is mandatory; remove any internal ECharts legend.
    clean_option.pop("legend", None)

    legend_items = _normalize_legend(clean_option, tokens, legend)
    display_title = str(title).strip().upper()
    display_subtitle = str(subtitle).strip()
    display_takeaway = str(takeaway).strip()
    if rows is None:
        rows_text = ""
    elif isinstance(rows, bool):
        raise TypeError("rows must be an int or string")
    elif isinstance(rows, int):
        rows_text = "%s rows" % format(rows, ",")
    else:
        raw_rows = str(rows).strip()
        rows_text = raw_rows if "row" in raw_rows.lower() else raw_rows + " rows"
    provenance = " · ".join(part for part in (str(source).strip(), rows_text, str(metric).strip()) if part)

    html_text = _build_card_html(
        option=clean_option,
        tokens=tokens,
        title=display_title,
        subtitle=display_subtitle,
        takeaway=display_takeaway,
        provenance=provenance,
        legend_items=legend_items,
        width=int(width),
        height=int(height),
    )

    result: Dict[str, Any] = {
        "png_path": None,
        "html_path": None,
        "width_px": int(width) * int(png_scale),
        "height_px": int(height) * int(png_scale),
        "title": display_title,
        "provenance": provenance,
        "legend_items": legend_items,
    }

    if out_html is not None:
        html_path = Path(out_html)
        html_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_html = html_path.with_name(html_path.name + ".tmp")
        tmp_html.write_text(html_text, encoding="utf-8")
        os.replace(tmp_html, html_path)
        result["html_path"] = str(html_path)

    if out_png is not None:
        png_path = Path(out_png)
        png_path.parent.mkdir(parents=True, exist_ok=True)
        pixels = _render_png(html_text, png_path, int(width), int(height), int(png_scale))
        result["png_path"] = str(png_path)
        result["png_size"] = list(pixels)

    return result


# ---------------------------------------------------------------------------
# Sample chart (Door 15 — real dataset, theme preview)
# ---------------------------------------------------------------------------


def build_sample_chart(
    out_dir: Optional[Union[str, Path]] = None,
    stem: str = "sample_kc_chart",
    html_only: bool = False,
) -> Dict[str, Any]:
    """Render the repo sample chart from the real Door 15 dataset."""
    import pandas as pd

    tokens = KC_TOKENS
    target_dir = Path(out_dir) if out_dir is not None else SHARED_DIR
    dataset_path = SHARED_DIR / "datasets" / "door15_rel_vol_regime.parquet"
    if not dataset_path.is_file():
        raise FileNotFoundError(
            "Missing %s — run `python3 shared/extract_clean_datasets.py` first." % dataset_path
        )
    frame = pd.read_parquet(dataset_path)
    frame["month"] = frame["ts_utc"].dt.strftime("%Y-%m")
    monthly = (
        frame.groupby("month", as_index=True)
        .agg(vix=("vix", "mean"), rv=("rv_24h", "mean"))
        .sort_index()
    )
    months = [str(m) for m in monthly.index.tolist()]
    vix_values = [round(float(v), 2) for v in monthly["vix"].tolist()]
    rv_annualized = [
        round(float(v) * math.sqrt(252.0 * 6.5) * 100.0, 2) for v in monthly["rv"].tolist()
    ]
    threshold = round(float(monthly["vix"].mean()), 1)

    option: Dict[str, Any] = {
        "grid": {"left": 44, "right": 46, "top": 30, "bottom": 26, "containLabel": False},
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow", "shadowStyle": {"color": "rgba(0,229,255,0.05)"}},
        },
        "xAxis": {
            "type": "category",
            "data": months,
            "axisLabel": {"interval": 2, "hideOverlap": True},
        },
        "yAxis": [
            {
                "type": "value",
                "name": "VIX",
                "nameGap": 8,
                "nameTextStyle": {"align": "left"},
                "min": 0,
                "splitNumber": 4,
            },
            {
                "type": "value",
                "name": "RV % ANN",
                "position": "right",
                "splitLine": {"show": False},
                "axisLine": {"show": True, "lineStyle": {"color": _hex_rgba(tokens["gold"], 0.35)}},
                "axisLabel": {"color": _hex_rgba(tokens["gold"], 0.9)},
                "nameTextStyle": {"color": _hex_rgba(tokens["gold"], 0.9), "align": "right"},
                "scale": True,
            },
        ],
        "series": [
            {
                "name": "VIX · monthly mean",
                "type": "bar",
                "yAxisIndex": 0,
                "data": vix_values,
                "barMaxWidth": 9,
                "barCategoryGap": "22%",
                "itemStyle": {"color": _hex_rgba(tokens["cyan"], 0.55)},
                "emphasis": {"itemStyle": {"color": tokens["cyan"]}},
                "markLine": {
                    "silent": True,
                    "symbol": "none",
                    "animation": False,
                    "data": [
                        {
                            "yAxis": threshold,
                            "lineStyle": {"color": tokens["gold"], "type": "dashed", "width": 1.2},
                            "label": {
                                "show": True,
                                "formatter": "LONG-RUN MEAN %.1f" % threshold,
                                "color": tokens["gold"],
                                "fontSize": 9,
                                "fontFamily": tokens["mono"],
                                "position": "insideEndTop",
                            },
                        },
                        {
                            "yAxis": 0,
                            "lineStyle": {"color": _hex_rgba(tokens["muted"], 0.4), "width": 1},
                            "label": {"show": False},
                        },
                    ],
                },
            },
            {
                "name": "Realized vol · annualized",
                "type": "line",
                "yAxisIndex": 1,
                "data": rv_annualized,
                "symbol": "none",
                "smooth": 0.2,
                "lineStyle": {"color": tokens["green"], "width": 1.8},
                "itemStyle": {"color": tokens["green"]},
                "z": 5,
            },
        ],
    }

    legend = [
        {"name": "VIX · monthly mean", "color": tokens["cyan"], "kind": "bar"},
        {"name": "Realized vol · annualized", "color": tokens["green"], "kind": "line"},
        {"name": "Long-run mean VIX %.1f" % threshold, "color": tokens["gold"], "kind": "dash"},
    ]

    png_path = None if html_only else target_dir / (stem + ".png")
    html_path = target_dir / (stem + ".html")
    return render_kc_chart(
        option,
        title="Door 15 · Volatility Regime Monitor",
        subtitle="ES hourly · VIX / VIX9D / VIX3M · monthly aggregates · %s → %s" % (months[0], months[-1]),
        takeaway=(
            "Monthly realized volatility tracks the VIX regime: expansion episodes cluster "
            "when the VIX bar rises above its long-run mean."
        ),
        source="shared/datasets/door15_rel_vol_regime.parquet",
        rows=int(len(frame)),
        metric="monthly mean VIX · annualized 24h RV",
        out_png=png_path,
        out_html=html_path,
        legend=legend,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render the KC Orderflow Terminal ECharts sample chart (PNG + interactive HTML)."
    )
    parser.add_argument("--out-dir", default=None, help="Output directory (default: shared/).")
    parser.add_argument("--stem", default="sample_kc_chart", help="Output file stem.")
    parser.add_argument("--html-only", action="store_true", help="Skip PNG export (no browser needed).")
    parser.add_argument("--quiet", action="store_true", help="Suppress the summary output.")
    args = parser.parse_args(argv)
    result = build_sample_chart(out_dir=args.out_dir, stem=args.stem, html_only=args.html_only)
    if not args.quiet:
        if result.get("png_path"):
            print(
                "[kc_echarts_renderer] PNG  : %s (%dx%d px)"
                % (result["png_path"], result["png_size"][0], result["png_size"][1])
            )
        print("[kc_echarts_renderer] HTML : %s" % result["html_path"])
        print("[kc_echarts_renderer] OK: %s" % result["title"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
