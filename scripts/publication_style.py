"""Shared, restrained styling for thesis presentation figures."""

from __future__ import annotations

import matplotlib as mpl


INK = "#202725"
MUTED = "#60706a"
GRID = "#e4e9e5"
REFERENCE = "#303c39"
COLORS = {
    "PCC": "#b36d46",
    "Linear": "#687e83",
    "Ridge2": "#946d7d",
    "Ridge3": "#a88736",
    "KNN": "#786ca1",
    "FFNN": "#3e8b65",
    "PCC IK": "#b36d46",
    "PCC+NN IK": "#3e8b65",
    "PCC + Linear Regression": "#687e83",
    "PCC + Polynomial Ridge": "#a88736",
    "PCC + KNN": "#786ca1",
    "PCC + NN": "#3e8b65",
}


def use_style() -> None:
    mpl.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.edgecolor": "#a8b2ac", "axes.linewidth": 0.7,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.labelcolor": INK, "text.color": INK,
        "grid.color": GRID, "grid.linewidth": 0.55,
        "lines.linewidth": 1.8, "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none", "pdf.fonttype": 42,
    })


def clean_axes(ax, grid_axis: str = "y") -> None:
    ax.grid(axis=grid_axis, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

