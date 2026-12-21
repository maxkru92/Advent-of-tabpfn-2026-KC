#!/usr/bin/env python3
"""KC ECharts scaling chart (HTML) from results/metrics.json only.

KC design system v2.0: canvas #04080c, cyan #00e5ff TabPFN-4, green
#00ffbb gains, red #ff0055 tail/loss, gold #d4af37 thresholds,
tabular-nums, 1px hairlines, terminal-card footer with takeaway/source.
No numbers are hand-typed: every value comes from metrics.json.
"""
import json, sys
from pathlib import Path

def main(metrics_path="results/metrics.json", out="results/scaling_brier_vs_rows.html"):
    doc = json.loads(Path(metrics_path).read_text())
    arms = {k: v for k, v in doc["results"].items() if "brier" in v}
    series = {}
    for k, v in arms.items():
        series.setdefault(v.get("arm", k), []).append([v["context_rows"], v["brier"]])
    for v in series.values(): v.sort()
    colors = {"tabpfn4": "#00e5ff", "tabpfn35": "#8b5cf6", "histgb": "#00ffbb",
              "logreg": "#3b82f6", "climatology": "#d4af37"}
    echarts_series = [{"name": name, "type": "line", "smooth": False,
                       "symbol": "circle", "data": pts,
                       "lineStyle": {"color": colors.get(name, "#8fa3ad"), "width": 2},
                       "itemStyle": {"color": colors.get(name, "#8fa3ad")}}
                      for name, pts in sorted(series.items())]
    option = {"backgroundColor": "#04080c", "animation": False,
              "title": {"text": "DOOR 01 — BRIER VS CONTEXT ROWS",
                        "subtext": f"Binance BTCUSDT 1m · mode={doc['mode']} · KRUPP CAPITAL · QUANT RESEARCH",
                        "textStyle": {"color": "#c8d6dc"}, "subtextStyle": {"color": "#8fa3ad"}},
              "tooltip": {"trigger": "axis"}, "legend": {"textStyle": {"color": "#c8d6dc"}},
              "xAxis": {"type": "log", "name": "context rows",
                        "axisLine": {"lineStyle": {"color": "#16242e"}},
                        "axisLabel": {"color": "#8fa3ad"}},
              "yAxis": {"type": "value", "name": "Brier (lower better)",
                        "axisLine": {"lineStyle": {"color": "#16242e"}},
                        "splitLine": {"lineStyle": {"color": "#16242e"}},
                        "axisLabel": {"color": "#8fa3ad"}},
              "series": echarts_series}
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<script src="https://cdn.jsdelivr.net/npm/echarts@5.6.0/dist/echarts.min.js"></script>
<style>body{{background:#04080c;color:#c8d6dc;font-family:monospace;
font-variant-numeric:tabular-nums}}#c{{width:1400px;height:700px}}
footer{{background:#0e1820;border-top:1px solid #16242e;padding:12px}}</style></head>
<body><div id="c"></div><footer>TAKEAWAY: see metrics.json bootstrap CIs ·
SOURCE: Binance Vision BTCUSDT 1m (CC BY-NC-SA 4.0) · {doc['mode']}</footer>
<script>echarts.init(document.getElementById('c')).setOption({json.dumps(option)});</script>
</body></html>"""
    Path(out).write_text(html); print(f"wrote {out} series={list(series)}")

if __name__ == "__main__":
    main(*sys.argv[1:])
