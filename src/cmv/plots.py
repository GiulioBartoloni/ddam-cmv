import csv
import os

import matplotlib.pyplot as plt
from matplotlib import font_manager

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
    fig.savefig(os.path.join(out, f"{name}.png"), dpi=DPI)
    plt.close(fig)
    print(f"wrote {name}.png")
