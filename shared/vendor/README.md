# Vendored third-party assets

| File | Version | License | Source |
| --- | --- | --- | --- |
| `echarts.min.js` | Apache ECharts 5.6.0 | Apache-2.0 (header retained in file) | `https://cdn.jsdelivr.net/npm/echarts@5.6.0/dist/echarts.min.js` |

`echarts.min.js` is inlined by `shared/kc_echarts_renderer.py` into every exported
HTML chart so interactive charts work offline. Do not edit the minified file.
