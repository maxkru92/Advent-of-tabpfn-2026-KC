/* ============================================================================
 * KC Orderflow Terminal — Apache ECharts design theme
 * Krupp Capital · Advent of TabPFN-4
 *
 * Tokens, ECharts helpers and colour ramps are taken from the original
 * Krupp Capital Orderflow Terminal:
 *   web/terminal/js/options/theme.js  (ECharts base, axisStyle, tooltipStyle,
 *                                      divergingRamp, cyanRamp, ivRamp, ...)
 *   web/terminal/css/tokens.css       (binding KC palette)
 *
 * Works in the browser (window.KCTheme) and in Node (module.exports) for
 * deterministic tests. Pure functions only — no DOM access required.
 * ========================================================================== */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.KCTheme = factory();
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  // Binding KC palette — keep in sync with the original Orderflow Terminal.
  // shared/kc_echarts_renderer.py parses this block for card CSS + legend swatches.
  var TOKENS = Object.freeze({
    bg: '#04080c',
    panel: '#0a1218',
    panel2: '#0e1820',
    panel3: '#0c161d',
    border: '#16242e',
    border2: '#1d3340',
    text: '#c8d6dc',
    muted: '#5a7280',
    faint: '#3a4a55',
    grid: '#0f1a22',
    cyan: '#00e5ff',
    green: '#00ffbb',
    red: '#ff0055',
    gold: '#d4af37',
    violet: '#8b5cf6',
    blue: '#3b82f6',
    amber: '#f59e0b',
    magenta: '#fb7185',
    mono: 'ui-monospace, "SF Mono", "Roboto Mono", Menlo, Consolas, monospace',
    sans: '-apple-system, BlinkMacSystemFont, "SF Pro Text", Inter, "Segoe UI", sans-serif',
    tooltipBg: 'rgba(6,12,17,0.95)',
    splitLine: 'rgba(22,36,46,0.6)',
    gridLine: 'rgba(22,36,46,0.5)',
    axisLine: 'rgba(22,36,46,0.9)'
  });

  var SERIES_PALETTE = [TOKENS.cyan, TOKENS.green, TOKENS.gold, TOKENS.red, TOKENS.violet, TOKENS.blue, TOKENS.amber];
  var DASH = '—';

  // --- colour helpers ------------------------------------------------------

  /** #rrggbb → {r,g,b}; tolerant of rgb()/hsl() passthrough by returning null. */
  function hexToRgb(hex) {
    var m = /^#?([0-9a-f]{6})$/i.exec(String(hex || '').trim());
    if (!m) return null;
    var n = parseInt(m[1], 16);
    return { r: (n >> 16) & 255, g: (n >> 8) & 255, b: n & 255 };
  }

  /** Blend two CSS hex colours. t=0 → a, t=1 → b. Unknown colours degrade to a. */
  function mix(a, b, t) {
    var ca = hexToRgb(a);
    var cb = hexToRgb(b);
    if (!ca || !cb) return a;
    var k = Math.max(0, Math.min(1, Number(t) || 0));
    var ch = function (x, y) { return Math.round(x + (y - x) * k).toString(16).padStart(2, '0'); };
    return '#' + ch(ca.r, cb.r) + ch(ca.g, cb.g) + ch(ca.b, cb.b);
  }

  /** rgba() from a hex colour + alpha (axis splines, soft fills, hover states). */
  function alpha(hex, a) {
    var c = hexToRgb(hex);
    if (!c) return hex;
    return 'rgba(' + c.r + ',' + c.g + ',' + c.b + ',' + Math.max(0, Math.min(1, Number(a) || 0)) + ')';
  }

  /** Diverging red → panel → green ramp for signed values (inversion maps, delta). */
  function divergingRamp(t) {
    t = t || TOKENS;
    var panel = mix(t.panel2, t.panel, 0.5);
    return [
      t.red,
      mix(t.red, panel, 0.62),
      mix(t.red, panel, 0.86),
      panel,
      mix(t.green, panel, 0.86),
      mix(t.green, panel, 0.62),
      t.green
    ];
  }

  /** Monochrome cyan ramp for unsigned magnitudes (vega/theta/OI heat). */
  function cyanRamp(t) {
    t = t || TOKENS;
    var base = mix(t.panel2, t.panel, 0.4);
    return [
      base,
      mix(t.cyan, base, 0.18),
      mix(t.cyan, base, 0.42),
      mix(t.cyan, base, 0.7),
      mix(t.cyan, t.text, 0.25)
    ];
  }

  /** Multi-stop surface ramp: deep panel → cyan shadow → KC cyan → pale cyan. */
  function surfaceCyanRamp(t) {
    t = t || TOKENS;
    return [
      mix(t.panel2, '#000000', 0.4),
      mix(t.panel2, t.cyan, 0.32),
      mix(t.panel2, t.cyan, 0.62),
      t.cyan,
      mix(t.cyan, '#ffffff', 0.58)
    ];
  }

  /** Cyan → gold ramp for the IV surface (and its legend swatch). */
  function ivRamp(t) {
    t = t || TOKENS;
    var base = mix(t.panel2, t.panel, 0.5);
    return [
      base,
      mix(t.cyan, base, 0.28),
      mix(t.cyan, base, 0.62),
      t.cyan,
      mix(t.cyan, t.gold, 0.55),
      t.gold
    ];
  }

  function monoFamily(t) { return (t && t.mono) || TOKENS.mono; }
  function sansFamily(t) { return (t && t.sans) || TOKENS.sans; }

  // --- ECharts base styles (identical to Orderflow Terminal theme.js) ------

  /** ECharts base: transparent canvas, mono type, no animation (desk screens, perf). */
  function baseOption(t) {
    t = t || TOKENS;
    return {
      backgroundColor: 'transparent',
      animation: false,
      animationDuration: 0,
      animationDurationUpdate: 0,
      textStyle: { color: t.text, fontFamily: monoFamily(t), fontSize: 10 }
    };
  }

  /** Axis styling shared by every cartesian panel. */
  function axisStyle(t, extra) {
    t = t || TOKENS;
    return Object.assign(
      {
        axisLine: { lineStyle: { color: t.border } },
        axisTick: { show: false },
        axisLabel: { color: t.muted, fontSize: 9, fontFamily: monoFamily(t) },
        splitLine: { lineStyle: { color: t.splitLine } },
        nameTextStyle: { color: t.muted, fontSize: 9, fontFamily: monoFamily(t) }
      },
      extra || {}
    );
  }

  /** Tooltip styling: rgba(6,12,17,.95), 1px --line border, soft shadow. */
  function tooltipStyle(t, extra) {
    t = t || TOKENS;
    return Object.assign(
      {
        backgroundColor: t.tooltipBg,
        borderColor: t.border,
        borderWidth: 1,
        padding: [7, 9],
        textStyle: { color: t.text, fontFamily: monoFamily(t), fontSize: 10, lineHeight: 15 },
        extraCssText: 'box-shadow:0 8px 28px rgba(0,0,0,.65);border-radius:3px;backdrop-filter:blur(2px);'
      },
      extra || {}
    );
  }

  /** Legend styling (used only if an option keeps an internal ECharts legend). */
  function legendStyle(t, extra) {
    t = t || TOKENS;
    return Object.assign(
      {
        textStyle: { color: t.muted, fontSize: 9, fontFamily: monoFamily(t) },
        itemWidth: 9,
        itemHeight: 7,
        itemGap: 10,
        inactiveColor: '#3a4a55'
      },
      extra || {}
    );
  }

  function axisPointerStyle(t, type) {
    t = t || TOKENS;
    if (type === 'cross') {
      return {
        type: 'cross',
        crossStyle: { color: alpha(t.cyan, 0.35) },
        lineStyle: { color: alpha(t.cyan, 0.35), type: 'dashed' }
      };
    }
    return { type: 'shadow', shadowStyle: { color: 'rgba(0,229,255,0.05)' } };
  }

  /** MarkLine factory: silent, no symbols, mono 9px label, KC line styling. */
  function markLineStyle(t, opts) {
    t = t || TOKENS;
    var o = opts || {};
    var lineStyle = Object.assign(
      { color: alpha(t.muted, 0.5), type: 'solid', width: 1 },
      o.lineStyle || {}
    );
    var label = {
      show: Boolean(o.label),
      formatter: o.label || '',
      color: o.labelColor || lineStyle.color,
      fontSize: 9,
      fontFamily: monoFamily(t),
      position: o.position || 'insideEndTop'
    };
    return {
      silent: true,
      symbol: 'none',
      animation: false,
      precision: 2,
      lineStyle: lineStyle,
      label: label,
      data: o.data || []
    };
  }

  // --- number formatting (mirrors Orderflow Terminal formatters) -----------

  function fmtUsdAxis(v) {
    if (!Number.isFinite(v)) return DASH;
    var abs = Math.abs(v);
    var sign = v < 0 ? '−' : '';
    if (abs >= 1e9) return sign + '$' + (abs / 1e9).toFixed(1) + 'B';
    if (abs >= 1e6) return sign + '$' + (abs / 1e6).toFixed(1) + 'M';
    if (abs >= 1e3) return sign + '$' + (abs / 1e3).toFixed(0) + 'K';
    return sign + '$' + abs.toFixed(0);
  }

  function fmtUsd(v) {
    if (!Number.isFinite(v)) return DASH;
    var abs = Math.abs(v);
    var sign = v < 0 ? '−$' : '$';
    if (abs >= 1e9) return sign + (abs / 1e9).toFixed(2) + 'B';
    if (abs >= 1e6) return sign + (abs / 1e6).toFixed(2) + 'M';
    if (abs >= 1e3) return sign + (abs / 1e3).toFixed(1) + 'K';
    return sign + abs.toFixed(0);
  }

  function fmtMillions(v) {
    if (!Number.isFinite(v)) return DASH;
    var abs = Math.abs(v);
    var digits = abs >= 100 ? 0 : abs >= 10 ? 1 : 2;
    return (v < 0 ? '−' : '') + '$' + abs.toLocaleString('en-US', {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits
    }) + 'M';
  }

  function fmtBillions(v) {
    if (!Number.isFinite(v)) return DASH;
    var abs = Math.abs(v);
    var digits = abs >= 100 ? 0 : 1;
    return (v < 0 ? '−' : '') + '$' + abs.toLocaleString('en-US', {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits
    }) + 'B';
  }

  function fmtIv(v, digits) {
    if (!Number.isFinite(v)) return DASH;
    return (v * 100).toFixed(digits === undefined ? 1 : digits) + '%';
  }

  function fmtGreek(v, digits) {
    if (!Number.isFinite(v)) return DASH;
    var d = digits === undefined ? 2 : digits;
    var abs = Math.abs(v);
    if (abs === 0) return (0).toFixed(d);
    if (abs >= 1000) return v.toFixed(0);
    if (abs >= 10) return v.toFixed(Math.min(d, 1));
    if (abs >= 0.01) return v.toFixed(Math.max(d, 3));
    return v.toExponential(2);
  }

  function fmtInt(v) {
    if (!Number.isFinite(v)) return DASH;
    return Math.round(v).toLocaleString('en-US');
  }

  function fmtCompact(v) {
    if (!Number.isFinite(v)) return DASH;
    var abs = Math.abs(v);
    var s = v < 0 ? '−' : '';
    if (abs >= 1e9) return s + (abs / 1e9).toFixed(2) + 'B';
    if (abs >= 1e6) return s + (abs / 1e6).toFixed(2) + 'M';
    if (abs >= 1e3) return s + (abs / 1e3).toFixed(0) + 'K';
    return s + abs.toFixed(0);
  }

  function fmtSignedPct(v, digits) {
    if (!Number.isFinite(v)) return DASH;
    var d = digits === undefined ? 2 : digits;
    return (v < 0 ? '−' : '+') + Math.abs(v).toFixed(d) + '%';
  }

  function fmtExpiry(expiry) {
    if (!expiry) return DASH;
    var m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(String(expiry));
    return m ? m[2] + '-' + m[3] : String(expiry);
  }

  function fmtExpiryLong(expiry) {
    if (!expiry) return DASH;
    var m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(String(expiry));
    return m ? m[2] + '-' + m[3] + '-' + m[1].slice(2) : String(expiry);
  }

  /** Two-column KC tooltip markup (matches Orderflow Terminal options charts). */
  function tooltipHtml(t, title, rows) {
    t = t || TOKENS;
    var body = (rows || []).map(function (r) {
      return '<div style="display:flex;justify-content:space-between;gap:16px;line-height:15px">' +
        '<span style="color:' + t.muted + '">' + r.k + '</span>' +
        '<span style="color:' + (r.color || t.text) + ';font-variant-numeric:tabular-nums">' + r.v + '</span></div>';
    }).join('');
    return '<div style="min-width:168px;font-family:' + monoFamily(t) + ';font-size:10px">' +
      '<div style="color:' + t.text + ';letter-spacing:.08em;font-weight:600;margin-bottom:5px">' + title + '</div>' +
      body + '</div>';
  }

  // --- option normalisation ------------------------------------------------

  function isPlainObject(value) {
    return value !== null && typeof value === 'object' && !Array.isArray(value) && !(value instanceof Date);
  }

  function cloneDeep(value) {
    if (Array.isArray(value)) return value.map(cloneDeep);
    if (isPlainObject(value)) {
      var out = {};
      Object.keys(value).forEach(function (key) { out[key] = cloneDeep(value[key]); });
      return out;
    }
    return value;
  }

  /** Deep merge: plain objects merge recursively; everything else is replaced. */
  function deepMerge(base, override) {
    if (!isPlainObject(base) || !isPlainObject(override)) {
      return override === undefined ? cloneDeep(base) : cloneDeep(override);
    }
    var out = cloneDeep(base);
    Object.keys(override).forEach(function (key) {
      if (isPlainObject(out[key]) && isPlainObject(override[key])) out[key] = deepMerge(out[key], override[key]);
      else out[key] = cloneDeep(override[key]);
    });
    return out;
  }

  function tooltipNumber(v) {
    var n = Number(v);
    if (!Number.isFinite(n)) return String(v);
    var abs = Math.abs(n);
    var digits = abs >= 1000 ? 1 : abs >= 100 ? 1 : abs >= 1 ? 2 : abs >= 0.01 ? 3 : 5;
    return n.toLocaleString('en-US', { minimumFractionDigits: 0, maximumFractionDigits: digits });
  }

  /** Default KC-styled axis tooltip when an option defines no custom formatter. */
  function defaultAxisTooltip(t, params) {
    var list = (Array.isArray(params) ? params : [params]).filter(Boolean);
    if (!list.length) return '';
    var title = list[0].axisValueLabel || list[0].axisValue || list[0].name || '';
    var rows = [];
    for (var i = 0; i < list.length; i += 1) {
      var p = list[i];
      var v = p.value;
      if (v && typeof v === 'object' && !Array.isArray(v)) v = v.value;
      if (Array.isArray(v)) v = v[v.length - 1];
      var color = t.text;
      if (typeof p.color === 'string') color = p.color;
      else if (p.data && p.data.itemStyle && p.data.itemStyle.color) color = p.data.itemStyle.color;
      else if (p.seriesType === 'line') color = t.cyan;
      var text;
      if (v === null || v === undefined || v === '') text = DASH;
      else if (typeof v === 'number') text = tooltipNumber(v);
      else if (!Number.isNaN(Number(v)) && typeof v === 'string' && v.trim() !== '') text = tooltipNumber(v);
      else text = String(v);
      rows.push({ k: p.seriesName || p.name || '', v: text, color: color });
    }
    return tooltipHtml(t, String(title).toUpperCase(), rows);
  }

  function enrichMarkLine(t, markLine) {
    if (!markLine || typeof markLine !== 'object') return markLine;
    var base = {
      silent: true,
      symbol: 'none',
      animation: false,
      lineStyle: { color: alpha(t.muted, 0.5), width: 1, type: 'solid' },
      label: { show: false, color: t.muted, fontSize: 9, fontFamily: monoFamily(t) }
    };
    var merged = deepMerge(base, markLine);
    merged.silent = true;
    merged.symbol = 'none';
    merged.animation = false;
    if (Array.isArray(merged.data)) {
      merged.data = merged.data.map(function (item) {
        if (!isPlainObject(item)) return item;
        var next = cloneDeep(item);
        if (next.label && isPlainObject(next.label)) {
          next.label = deepMerge({ fontSize: 9, fontFamily: monoFamily(t), color: t.muted }, next.label);
        }
        return next;
      });
    }
    return merged;
  }

  function normalizeSeries(t, series, index) {
    if (!isPlainObject(series)) return series;
    var out = cloneDeep(series);
    out.animation = false;
    if (!out.name) out.name = 'series ' + (index + 1);
    if (out.type === 'line') {
      if (out.symbol === undefined) out.symbol = 'none';
      if (out.connectNulls === undefined) out.connectNulls = false;
    }
    if (out.markLine) out.markLine = enrichMarkLine(t, out.markLine);
    if (out.markArea && out.markArea.silent === undefined) out.markArea.silent = true;
    if (out.type === 'bar' && out.barCategoryGap === undefined) out.barCategoryGap = '12%';
    return out;
  }

  function normalizeAxis(t, axis) {
    if (!isPlainObject(axis)) return axis;
    var defaults = axisStyle(t);
    var merged = deepMerge(defaults, axis);
    if (merged.nameTextStyle && merged.nameTextStyle.fontSize === undefined) {
      merged.nameTextStyle = deepMerge({ fontSize: 8, fontFamily: monoFamily(t), color: t.muted }, merged.nameTextStyle);
    }
    return merged;
  }

  /**
   * Apply the KC theme to an ECharts option without mutating the input:
   * baseOption, mono 9px axes, KC tooltip rgba(6,12,17,0.95), markLine styling,
   * animation off everywhere. Bottom legend/footer chrome is rendered by
   * shared/kc_echarts_renderer.py.
   */
  function applyToOption(option, theme) {
    var t = theme && theme.bg ? theme : TOKENS;
    var opt = cloneDeep(option || {});
    var base = baseOption(t);

    if (opt.backgroundColor === undefined) opt.backgroundColor = base.backgroundColor;
    opt.animation = false;
    if (opt.animationDuration === undefined) opt.animationDuration = 0;
    if (opt.animationDurationUpdate === undefined) opt.animationDurationUpdate = 0;
    opt.textStyle = deepMerge(base.textStyle, opt.textStyle || {});
    // KC series palette: uncoloured series must never fall back to ECharts defaults.
    if (opt.color === undefined) opt.color = SERIES_PALETTE.slice();

    // Tooltip: always KC rgba(6,12,17,0.95) by default; keep user trigger/formatter.
    var userTooltip = isPlainObject(opt.tooltip) ? opt.tooltip : {};
    if (!userTooltip.trigger) userTooltip.trigger = 'axis';
    opt.tooltip = deepMerge(tooltipStyle(t), userTooltip);
    if (!opt.tooltip.formatter && opt.tooltip.trigger === 'axis') {
      opt.tooltip.formatter = function (params) { return defaultAxisTooltip(t, params); };
    }
    if (!opt.tooltip.axisPointer) opt.tooltip.axisPointer = axisPointerStyle(t, 'shadow');
    if (opt.tooltip.confine === undefined) opt.tooltip.confine = true;

    if (!opt.grid) opt.grid = { left: 56, right: 26, top: 16, bottom: 26, containLabel: false };

    ['xAxis', 'yAxis'].forEach(function (key) {
      if (!opt[key]) return;
      if (Array.isArray(opt[key])) opt[key] = opt[key].map(function (axis) { return normalizeAxis(t, axis); });
      else opt[key] = normalizeAxis(t, opt[key]);
    });

    if (opt.legend) opt.legend = deepMerge(legendStyle(t), opt.legend);

    if (opt.visualMap) {
      var maps = Array.isArray(opt.visualMap) ? opt.visualMap : [opt.visualMap];
      maps.forEach(function (vm) {
        if (isPlainObject(vm) && isPlainObject(vm.textStyle)) {
          vm.textStyle = deepMerge({ color: t.muted, fontSize: 8, fontFamily: monoFamily(t) }, vm.textStyle);
        }
      });
    }

    if (Array.isArray(opt.series)) {
      opt.series = opt.series.map(function (s, i) { return normalizeSeries(t, s, i); });
    }
    return opt;
  }

  return {
    TOKENS: TOKENS,
    SERIES_PALETTE: SERIES_PALETTE,
    hexToRgb: hexToRgb,
    mix: mix,
    alpha: alpha,
    divergingRamp: divergingRamp,
    cyanRamp: cyanRamp,
    surfaceCyanRamp: surfaceCyanRamp,
    ivRamp: ivRamp,
    monoFamily: monoFamily,
    sansFamily: sansFamily,
    baseOption: baseOption,
    axisStyle: axisStyle,
    tooltipStyle: tooltipStyle,
    legendStyle: legendStyle,
    axisPointerStyle: axisPointerStyle,
    markLineStyle: markLineStyle,
    tooltipHtml: tooltipHtml,
    defaultAxisTooltip: defaultAxisTooltip,
    applyToOption: applyToOption,
    deepMerge: deepMerge,
    cloneDeep: cloneDeep,
    fmtUsdAxis: fmtUsdAxis,
    fmtUsd: fmtUsd,
    fmtMillions: fmtMillions,
    fmtBillions: fmtBillions,
    fmtIv: fmtIv,
    fmtGreek: fmtGreek,
    fmtInt: fmtInt,
    fmtCompact: fmtCompact,
    fmtSignedPct: fmtSignedPct,
    fmtExpiry: fmtExpiry,
    fmtExpiryLong: fmtExpiryLong
  };
});
