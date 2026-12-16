#!/usr/bin/env python3
"""KC Dark-Institutional plot theme for Matplotlib (with optional Seaborn support).

Exact brand palette used across every door of the Advent of TabPFN-4 repo:

    Background : #04080C
    Panel      : #0A1218
    Cyan       : #00E5FF
    Mint       : #00FFBB
    Gold       : #D4AF37
    Crimson    : #FF0055

Typical use::

    from shared.kc_plot_theme import apply_kc_theme, benchmark_bar_chart, save_figure

    apply_kc_theme()
    fig = benchmark_bar_chart(
        labels=["Baseline", "TabPFN-4"],
        values=[0.50, 0.58],
        title="Door 01 — ROC-AUC",
        ylabel="ROC-AUC",
        path="door-01-go-big-tabpfn4/results/benchmark.png",
    )

Run ``python3 shared/kc_plot_theme.py`` to regenerate the theme preview at
``shared/assets/kc_theme_preview.png``.
"""
from __future__ import annotations

import itertools
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

if "ipykernel" not in sys.modules and not sys.flags.interactive:
    os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

try:  # Seaborn is optional; the theme works with pure Matplotlib as well.
    import seaborn as sns
except ImportError:  # pragma: no cover - depends on environment
    sns = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# KC brand palette (exact values)
# ---------------------------------------------------------------------------
KC_BG = "#04080C"
KC_PANEL = "#0A1218"
KC_CYAN = "#00E5FF"
KC_MINT = "#00FFBB"
KC_GOLD = "#D4AF37"
KC_CRIMSON = "#FF0055"

# Supporting neutrals derived from the palette (text, grid, borders).
KC_TEXT = "#E6F2F7"
KC_MUTED = "#7E95A3"
KC_GRID = "#15262F"
KC_BORDER = "#1E3745"

KC_SERIES = [KC_CYAN, KC_MINT, KC_GOLD, KC_CRIMSON]
KC_COLORS: Dict[str, str] = {
    "bg": KC_BG,
    "panel": KC_PANEL,
    "cyan": KC_CYAN,
    "mint": KC_MINT,
    "gold": KC_GOLD,
    "crimson": KC_CRIMSON,
    "text": KC_TEXT,
    "muted": KC_MUTED,
    "grid": KC_GRID,
    "border": KC_BORDER,
}


def kc_palette(n: Optional[int] = None) -> list:
    """Return the KC series colors (cycled if more than four are requested)."""
    if n is None:
        return list(KC_SERIES)
    return list(itertools.islice(itertools.cycle(KC_SERIES), max(0, int(n))))


def kc_colormap(name: str = "kc_sequential") -> LinearSegmentedColormap:
    """Sequential colormap: panel -> cyan -> mint."""
    return LinearSegmentedColormap.from_list(name, [KC_PANEL, "#0B5E73", KC_CYAN, KC_MINT])


def kc_diverging_colormap(name: str = "kc_diverging") -> LinearSegmentedColormap:
    """Diverging colormap: crimson -> panel -> mint."""
    return LinearSegmentedColormap.from_list(name, [KC_CRIMSON, KC_PANEL, KC_MINT])


def _rc_params(font_scale: float = 1.0) -> Dict[str, Any]:
    return {
        # Canvas
        "figure.facecolor": KC_BG,
        "figure.edgecolor": KC_BG,
        "savefig.facecolor": KC_BG,
        "savefig.edgecolor": KC_BG,
        "savefig.bbox": "tight",
        "savefig.dpi": 300,
        "figure.dpi": 110,
        # Axes panel
        "axes.facecolor": KC_PANEL,
        "axes.edgecolor": KC_BORDER,
        "axes.linewidth": 0.9,
        "axes.labelcolor": KC_TEXT,
        "axes.labelsize": 11.0 * font_scale,
        "axes.titlesize": 13.0 * font_scale,
        "axes.titleweight": "bold",
        "axes.titlecolor": KC_TEXT,
        "axes.titlepad": 12.0,
        "axes.titlelocation": "left",
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": mpl.cycler(color=KC_SERIES),
        # Grid
        "grid.color": KC_GRID,
        "grid.linestyle": "-",
        "grid.linewidth": 0.7,
        "grid.alpha": 0.9,
        # Ticks
        "xtick.color": KC_MUTED,
        "ytick.color": KC_MUTED,
        "xtick.labelcolor": KC_TEXT,
        "ytick.labelcolor": KC_MUTED,
        "xtick.labelsize": 9.5 * font_scale,
        "ytick.labelsize": 9.5 * font_scale,
        "xtick.major.size": 0.0,
        "ytick.major.size": 0.0,
        # Lines & markers
        "lines.linewidth": 2.2,
        "lines.markersize": 5.0,
        "patch.linewidth": 0.0,
        # Text & fonts
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 10.5 * font_scale,
        "text.color": KC_TEXT,
        # Legend
        "legend.frameon": False,
        "legend.labelcolor": KC_TEXT,
        "legend.fontsize": 9.5 * font_scale,
        "legend.title_fontsize": 10.0 * font_scale,
        "legend.handlelength": 1.6,
        # Images / heatmaps
        "image.cmap": "kc_sequential",
    }


_CMAPS_REGISTERED = False


def apply_kc_theme(font_scale: float = 1.0, style: str = "dark_institutional") -> Dict[str, Any]:
    """Apply the KC dark-institutional theme to Matplotlib and (if installed) Seaborn.

    Safe to call repeatedly; colormaps are registered only once.
    Returns the rcParam dictionary that was applied.
    """
    global _CMAPS_REGISTERED
    rc = _rc_params(font_scale=font_scale)
    if sns is not None:
        sns.set_theme(style="dark", context="notebook", font_scale=font_scale, rc=rc)
    else:
        mpl.rcParams.update(rc)
    if not _CMAPS_REGISTERED:
        mpl.colormaps.register(kc_colormap(), name="kc_sequential", force=True)
        mpl.colormaps.register(kc_diverging_colormap(), name="kc_diverging", force=True)
        _CMAPS_REGISTERED = True
    return rc


def style_axes(
    ax: Any,
    *,
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    grid_axis: str = "y",
) -> Any:
    """Apply consistent panel styling to a single Matplotlib axes."""
    ax.set_facecolor(KC_PANEL)
    for spine_name in ("top", "right"):
        ax.spines[spine_name].set_visible(False)
    for spine_name in ("left", "bottom"):
        if spine_name in ax.spines:
            ax.spines[spine_name].set_color(KC_BORDER)
    ax.tick_params(axis="x", colors=KC_MUTED, labelcolor=KC_TEXT)
    ax.tick_params(axis="y", colors=KC_MUTED, labelcolor=KC_MUTED)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=KC_GRID, linewidth=0.7)
        ax.grid(False, axis="x" if grid_axis == "y" else "y")
    else:
        ax.grid(False)
    if title is not None:
        ax.set_title(title, loc="left", color=KC_TEXT, fontweight="bold")
    if xlabel is not None:
        ax.set_xlabel(xlabel, color=KC_TEXT)
    if ylabel is not None:
        ax.set_ylabel(ylabel, color=KC_TEXT)
    return ax


def add_watermark(fig: Figure, text: str = "Krupp Capital · Advent of TabPFN-4") -> None:
    """Add a subtle institutional footer to a figure."""
    fig.text(0.01, 0.01, text, color=KC_MUTED, fontsize=8, ha="left", va="bottom", alpha=0.9)


def save_figure(fig: Figure, path: Any, dpi: int = 300) -> Path:
    """Save a figure at high resolution with the KC background, creating folders as needed."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=dpi, facecolor=KC_BG, edgecolor=KC_BG, bbox_inches="tight")
    return target


def benchmark_bar_chart(
    labels: Sequence[str],
    values: Sequence[float],
    *,
    title: str,
    ylabel: str,
    path: Optional[Any] = None,
    highlight: Optional[int] = None,
    figsize: tuple = (8.6, 4.8),
    value_format: str = "{:.3f}",
    watermark: str = "Krupp Capital · Advent of TabPFN-4",
) -> Figure:
    """Horizontal benchmark bar chart in KC dark-institutional styling."""
    if not labels or len(labels) != len(values):
        raise ValueError("labels and values must be non-empty and have the same length")
    apply_kc_theme()
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(KC_BG)
    style_axes(ax, title=title, xlabel=None, ylabel=None, grid_axis="x")
    positions = list(range(len(labels)))[::-1]
    colors = [KC_BORDER] * len(labels)
    if highlight is not None and 0 <= highlight < len(labels):
        colors[highlight] = KC_CYAN
    max_abs = max(abs(float(value)) for value in values) or 1.0
    bars = ax.barh(positions, [float(value) for value in values], height=0.56, color=colors, edgecolor="none")
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_width() + max_abs * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            value_format.format(float(value)),
            va="center",
            ha="left",
            color=KC_TEXT,
            fontsize=9.5,
        )
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, color=KC_TEXT)
    ax.set_xlim(0, max_abs * 1.18)
    ax.set_ylabel(ylabel, color=KC_MUTED)
    ax.tick_params(axis="y", length=0)
    add_watermark(fig, watermark)
    fig.tight_layout(rect=(0.0, 0.045, 1.0, 1.0))
    if path is not None:
        save_figure(fig, path)
    return fig


def benchmark_line_chart(
    x: Sequence[Any],
    series: Dict[str, Sequence[float]],
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    path: Optional[Any] = None,
    figsize: tuple = (8.6, 4.8),
    watermark: str = "Krupp Capital · Advent of TabPFN-4",
) -> Figure:
    """Multi-series line chart (learning curves, calibration curves, equity paths)."""
    if not series:
        raise ValueError("series must contain at least one named series")
    apply_kc_theme()
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(KC_BG)
    style_axes(ax, title=title, xlabel=xlabel, ylabel=ylabel, grid_axis="y")
    colors = kc_palette(len(series))
    for color, (name, values) in zip(colors, series.items()):
        ax.plot(x, values, label=name, color=color, linewidth=2.2)
    ax.legend(loc="best", frameon=False)
    add_watermark(fig, watermark)
    fig.tight_layout(rect=(0.0, 0.045, 1.0, 1.0))
    if path is not None:
        save_figure(fig, path)
    return fig


def _render_preview(path: Path) -> Path:
    """Create the repo's illustrative theme preview (not benchmark results)."""
    apply_kc_theme()
    fig = plt.figure(figsize=(12.0, 5.6))
    fig.patch.set_facecolor(KC_BG)
    grid = fig.add_gridspec(
        1, 2, width_ratios=[1.0, 1.15], wspace=0.25, left=0.085, right=0.985, top=0.88, bottom=0.22
    )

    # Left panel: illustrative benchmark bars
    ax_left = fig.add_subplot(grid[0, 0])
    style_axes(ax_left, title="Benchmark panel · illustrative layout", grid_axis="x")
    labels = ["Baseline", "TabPFN-4 · raw", "TabPFN-4 · context-tuned"]
    values = [0.512, 0.548, 0.573]
    positions = [2, 1, 0]
    colors = [KC_BORDER, KC_GOLD, KC_CYAN]
    bars = ax_left.barh(positions, values, height=0.55, color=colors)
    for bar, value in zip(bars, values):
        ax_left.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height() / 2, "%.3f" % value, va="center", color=KC_TEXT, fontsize=9.5)
    ax_left.set_yticks(positions)
    ax_left.set_yticklabels(labels, color=KC_TEXT)
    ax_left.set_xlim(0.48, 0.60)
    ax_left.set_xlabel("Score (illustrative only)", color=KC_MUTED)

    # Right panel: illustrative curves
    ax_right = fig.add_subplot(grid[0, 1])
    style_axes(ax_right, title="Calibration / learning curves · illustrative", xlabel="Step", ylabel="Score", grid_axis="y")
    x = list(range(0, 11))
    series = {
        "Cyan series": [0.50, 0.53, 0.55, 0.565, 0.572, 0.577, 0.580, 0.582, 0.583, 0.584, 0.585],
        "Mint series": [0.50, 0.52, 0.535, 0.545, 0.550, 0.553, 0.555, 0.556, 0.557, 0.557, 0.558],
        "Gold series": [0.50, 0.515, 0.525, 0.530, 0.534, 0.537, 0.539, 0.540, 0.541, 0.541, 0.542],
        "Crimson series": [0.50, 0.51, 0.512, 0.515, 0.517, 0.519, 0.520, 0.521, 0.521, 0.522, 0.522],
    }
    for color, (name, values_line) in zip(kc_palette(4), series.items()):
        ax_right.plot(x, values_line, color=color, linewidth=2.2, label=name)
    ax_right.legend(loc="lower right", frameon=False, ncol=2, fontsize=8.5)
    ax_right.set_ylim(0.49, 0.60)

    # Color swatches footer
    swatches = [("Cyan", KC_CYAN), ("Mint", KC_MINT), ("Gold", KC_GOLD), ("Crimson", KC_CRIMSON)]
    for index, (name, color) in enumerate(swatches):
        x0 = 0.085 + index * 0.125
        fig.patches.append(
            mpl.patches.Rectangle((x0, 0.055), 0.015, 0.026, transform=fig.transFigure, facecolor=color, edgecolor="none")
        )
        fig.text(x0 + 0.019, 0.068, name + " " + color, color=KC_MUTED, fontsize=8, va="center")
    fig.text(0.985, 0.068, "Illustrative theme preview · not benchmark results", color=KC_MUTED, fontsize=8, ha="right", va="center")
    target = save_figure(fig, path, dpi=220)
    plt.close(fig)
    return target


def main() -> int:
    target = Path(__file__).resolve().parent / "assets" / "kc_theme_preview.png"
    written = _render_preview(target)
    print("[kc_plot_theme] preview written: %s" % written)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
