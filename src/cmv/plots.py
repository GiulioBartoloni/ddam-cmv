import csv
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.collections import Collection
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text

# The look shared by the talk figures (scripts/u1_figures.py, scripts/q2_figures.py), matching the slide deck.
# Plotting only: the scripts read small CSVs, so pandas-free matplotlib on the driver is enough
CREAM, NAVY, SLATE, RULE, TINT, GRID = "#f7f5f0", "#14213d", "#4a5568", "#d6d0c4", "#ebe7e0", "#e5e3de"
ORANGE, BLUE = "#b5541a", "#2f5d9e"
STYLE = {
    "font.family": "IBM Plex Sans", "font.size": 15, "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 15,
    "figure.facecolor": CREAM, "axes.facecolor": CREAM, "savefig.facecolor": CREAM,
    "text.color": NAVY, "axes.labelcolor": SLATE, "xtick.color": SLATE, "ytick.color": SLATE,
    "axes.edgecolor": RULE, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "ytick.left": False, "xtick.major.size": 0,
}
SIZE, DPI = (12, 6.75), 2666 / 12  # 16:9, 2666x1500 pixels


def setup(out: str) -> None:
    for f in ("IBMPlexSans-Regular.ttf", "IBMPlexSans-Bold.ttf"):
        font_manager.fontManager.addfont(os.path.join("config", "fonts", f))
    os.makedirs(out, exist_ok=True)


def read(path: str) -> list[dict]:
    # Rows of a small CSV, with every value that parses as a number turned into a float
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


def legend(fig, x: float, y: float, label: str, lw: float = 0, **marker) -> None:
    # A marker like the plot's (a circle unless the caller passes marker=); with lw > 0 also a short line through it, for line charts
    marker.setdefault("marker", "o")
    fig.lines.append(plt.Line2D([x - 0.02, x, x + 0.02], [y] * 3, markevery=[1], lw=lw, transform=fig.transFigure, **marker))
    fig.text(x + (0.035 if lw else 0.015), y, label, va="center", fontsize=14, color=SLATE)


def save(fig, out: str, name: str) -> None:
    save_both(fig, os.path.join(out, f"{name}.png"))
    print(f"wrote {name}.png")


def save_both(fig, path: str) -> None:
    # Two copies: cream for the slides at path, white for the report in a report/ folder next to it.
    # For the white copy every cream fill turns white (background, hollow points, label boxes, marker outlines),
    # so nothing shows as a faint cream patch on the white page. Cream text (on dark heatmap cells) stays.
    fig.savefig(path, dpi=DPI)
    cream = np.array(to_rgba(CREAM)[:3])

    def white(color):
        rgba = to_rgba(color)
        return (1, 1, 1, rgba[3]) if np.allclose(rgba[:3], cream) else color

    for obj in fig.findobj():
        if isinstance(obj, Patch):
            obj.set_facecolor(white(obj.get_facecolor()))
        elif isinstance(obj, Line2D):
            obj.set_markerfacecolor(white(obj.get_markerfacecolor()))
        elif isinstance(obj, Collection):
            obj.set_facecolor([white(c) for c in obj.get_facecolor()])
            obj.set_edgecolor([white(c) for c in obj.get_edgecolor()])
        elif isinstance(obj, Text) and obj.get_bbox_patch() is not None:
            obj.get_bbox_patch().set_facecolor(white(obj.get_bbox_patch().get_facecolor()))
    report = os.path.join(os.path.dirname(path), "report")
    os.makedirs(report, exist_ok=True)
    fig.savefig(os.path.join(report, os.path.basename(path)), dpi=DPI, facecolor="white")
    plt.close(fig)
