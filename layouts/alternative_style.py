"""Isolated plotting utilities for author-review alternative figures.

All outputs are written below ``results/alternate_figures``.  The active publication
figures and manuscript build are never imported or modified.
"""
from __future__ import annotations

from pathlib import Path
import textwrap

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties


ROOT = Path(__file__).resolve().parents[1]
ALT = ROOT / "results" / "alternate_figures"
MAIN = ALT / "main"
SUPP = ALT / "supplementary"
SOURCE = ALT / "source_data"
for directory in (MAIN, SUPP, SOURCE):
    directory.mkdir(parents=True, exist_ok=True)

MM = 1 / 25.4
COLORS = {
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "green": "#009E73",
    "orange": "#E69F00",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "yellow": "#F0E442",
    "black": "#202124",
    "grey": "#7A7A7A",
    "light": "#D9D9D9",
    "very_light": "#F3F4F5",
    "navy": "#17365D",
}

ARIAL_REGULAR = FontProperties(family="Arial")
ARIAL_BOLD = FontProperties(family="Arial", weight="bold")
def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.sans-serif": ["Arial"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.sf": "Arial",
            "font.size": 7,
            "axes.titlesize": 8,
            "axes.labelsize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "axes.linewidth": 0.65,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "lines.linewidth": 1.0,
            "patch.linewidth": 0.55,
            "figure.dpi": 150,
            "savefig.dpi": 600,
            "savefig.bbox": None,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def figsize(height_mm: float, width_mm: float = 180) -> tuple[float, float]:
    return width_mm * MM, height_mm * MM


def panel_label(ax, letter: str, *, x: float = -0.12, y: float = 1.04) -> None:
    """Render a true Arial Bold panel letter in every output format."""
    ax.text(
        x,
        y,
        letter.lower(),
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontproperties=ARIAL_BOLD,
        fontfamily="Arial",
        fontweight="bold",
        fontsize=9.5,
        color=COLORS["black"],
        clip_on=False,
        zorder=1000,
    )


def figure_panel_label(fig, letter: str, *, x: float, y: float) -> None:
    fig.text(
        x,
        y,
        letter.lower(),
        ha="left",
        va="top",
        fontproperties=ARIAL_BOLD,
        fontfamily="Arial",
        fontweight="bold",
        fontsize=9.5,
        color=COLORS["black"],
        zorder=1000,
    )


def aligned_panel_labels(
    fig,
    rows,
    *,
    x_pad_points: float = 14.0,
    y_pad_points: float = 11.0,
) -> None:
    """Align letters by row and keep them a fixed distance from each y-axis."""
    fig.canvas.draw()
    width_inches, height_inches = fig.get_size_inches()
    x_pad = x_pad_points / (72.0 * width_inches)
    y_pad = y_pad_points / (72.0 * height_inches)
    for row in rows:
        row = tuple(row)
        if not row:
            continue
        label_y = min(0.997, max(ax.get_position().y1 for _, ax in row) + y_pad)
        for letter, ax in row:
            figure_panel_label(
                fig,
                letter,
                x=max(0.004, ax.get_position().x0 - x_pad),
                y=label_y,
            )


def title(
    ax,
    text: str,
    *,
    loc: str = "left",
    wrap: bool = True,
    fontsize: float = 6.5,
) -> None:
    # Panel headings remain regular weight; only panel letters are bold.
    rendered = textwrap.fill(text, width=28, break_long_words=False) if wrap else text
    ax.set_title(rendered, loc=loc, fontproperties=ARIAL_REGULAR, fontsize=fontsize, pad=4, linespacing=1.05)


def rounded_legend(ax, *args, **kwargs):
    legend = ax.legend(*args, frameon=True, fancybox=True, **kwargs)
    frame = legend.get_frame()
    frame.set_facecolor("white")
    frame.set_edgecolor("#C9CED3")
    frame.set_linewidth(0.55)
    frame.set_alpha(0.96)
    frame.set_boxstyle("round,pad=0.3,rounding_size=0.8")
    return legend


def save(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    from publication_style import style_figure
    style_figure(fig, stem)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    fig.savefig(stem.with_suffix(".png"), dpi=600)
    plt.close(fig)


def export(frame, name: str) -> None:
    frame.to_csv(SOURCE / name, index=False)


def clean_axis(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
