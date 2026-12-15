import os
import matplotlib.pyplot as plt
from matplotlib import ticker

from cmv.certainty import MAIN
from cmv.config import data_path
from cmv.plots import BLUE, GRID, NAVY, ORANGE, SIZE, SLATE, STYLE, legend, read, setup

OUT = data_path("q3", "figures")
TRANSPARENT_STYLE = {**STYLE, "figure.facecolor": "none", "axes.facecolor": "none"}
STYLE_LABEL = {"hedging": "More hedges than\ncertainty words", "balanced": "Equal numbers\nof both", "certain": "More certainty words\nthan hedges"}
COLOR = {"hedging": BLUE, "balanced": SLATE, "certain": ORANGE}
ROWS = ["hedging", "balanced", "certain"]
LEVELS = ["none", "low", "high"]


def save_transparent(fig, out_dir: str, name: str) -> None:
    fig.savefig(os.path.join(out_dir, f"{name}.png"), dpi=200, transparent=True)
    plt.close(fig)


def percent(ax, axis: str = "x") -> None:
    target = ax.xaxis if axis == "x" else ax.yaxis
    target.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))


def signed(x: float) -> str:
    return f"{100 * x:+.1f}".replace("-", "−")


def style_gap(groups: dict, gaps: dict) -> None:
    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(left=0.25, right=0.93, top=0.90, bottom=0.2)
    for y, s in enumerate(ROWS):
        g = groups[MAIN, "style", s]
        ax.plot([g["lo"], g["hi"]], [y, y], color=COLOR[s], lw=4, solid_capstyle="butt", zorder=2)
        ax.plot(g["rate"], y, "o", ms=11, mfc=COLOR[s], mec=COLOR[s], mew=2, zorder=3)
        ax.annotate(f"{100 * g['rate']:.1f}%", (g["hi"], y), xytext=(10, 0), textcoords="offset points", va="center",
                    fontsize=16, fontweight="bold", color=NAVY)
        ax.text(-0.02, y - 0.08, f"{STYLE_LABEL[s]}  ", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=16, color=NAVY,
                linespacing=1.2)
        ax.text(-0.02, y + 0.25, f"{g['posts']:,.0f} posts  ", transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=12, color=SLATE)
    ax.set_yticks([])
    ax.set_ylim(len(ROWS) - 0.4, -0.6)
    ax.set_xlim(0, max(g["hi"] for k, g in groups.items() if k[1] == "style") * 1.25)
    percent(ax)
    ax.set_xlabel("posts where the OP awarded a delta")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    a = gaps[MAIN, "certain minus hedging"]
    fig.text(0.25, 0.07, f"Certain minus hedging, in points:  {signed(a['diff'])} [{signed(a['lo'])}, {signed(a['hi'])}]",
             fontsize=14, color=NAVY, fontweight="bold")
    save_transparent(fig, OUT, "1_style_gap")


def dose_response(groups: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=SIZE, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.84, bottom=0.2, wspace=0.08)
    panels = [("hedge_level", "Hedge words", BLUE), ("certain_level", "Certainty words", ORANGE)]
    top = max(g["hi"] for k, g in groups.items() if k[1] in ("hedge_level", "certain_level"))
    for ax, (measure, title, color) in zip(axes, panels):
        g = [groups[MAIN, measure, lv] for lv in LEVELS]
        x = range(len(LEVELS))
        ax.fill_between(x, [v["lo"] for v in g], [v["hi"] for v in g], color=color, alpha=0.16, lw=0, zorder=1)
        ax.plot(x, [v["rate"] for v in g], color=color, lw=3, marker="o", ms=13, zorder=3)
        for i, v in enumerate(g):
            ax.annotate(f"{100 * v['rate']:.1f}%", (i, v["rate"]), xytext=(0, 14), textcoords="offset points", ha="center", fontsize=15,
                        fontweight="bold", color=NAVY)
        ax.set_xticks(list(x), [f"{lv}\n{v['posts']:,.0f} posts" for lv, v in zip(LEVELS, g)], fontsize=14)
        ax.set_xlim(-0.35, 2.35)
        ax.set_ylim(0, top * 1.15)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        fig.text(ax.get_position().x0 + 0.005, 0.93, title, fontsize=16, color=NAVY, fontweight="bold", va="center")
    percent(axes[0], "y")
    axes[0].set_ylabel("posts where the OP awarded a delta")
    fig.text(0.5, 0.05, "how many such words the post has, per 100 words (none, up to the median of the posts that have any, above it)",
             ha="center", fontsize=13, color=SLATE)
    save_transparent(fig, OUT, "2_dose_response")


def adjusted(glm: dict) -> None:
    rows = [("hedge_rate", "More hedge words\n(+1 SD)"), ("certain_rate", "More certainty words\n(+1 SD)"),
            ("log_words", "Longer post\n(+1 SD of log length)")]
    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(left=0.25, right=0.93, top=0.90, bottom=0.17)
    ax.axvline(1, color=SLATE, lw=1, ls=(0, (4, 3)), zorder=1)
    for i, (term, label) in enumerate(rows):
        key = term in ("hedge_rate", "certain_rate")
        color = (BLUE if term == "hedge_rate" else ORANGE) if key else SLATE
        m = glm[MAIN, term]
        ax.plot([m["or_lo"], m["or_hi"]], [i, i], color=color, lw=4, solid_capstyle="butt", zorder=2)
        ax.plot(m["odds_ratio"], i, "o", ms=11, mfc=color, mec=color, mew=2, zorder=3)
        ax.annotate(f"×{m['odds_ratio']:.2f}", (m["or_hi"], i), xytext=(10, 0), textcoords="offset points", va="center",
                    fontsize=16, fontweight="bold", color=NAVY)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows], fontsize=15, color=NAVY, linespacing=1.2)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xscale("log")
    lows = [glm[MAIN, t]["or_lo"] for t, _ in rows]
    highs = [glm[MAIN, t]["or_hi"] for t, _ in rows]
    ax.set_xlim(0.9 * min(lows), 1.2 * max(highs))
    ax.xaxis.set_major_locator(ticker.FixedLocator([0.6, 0.7, 0.8, 0.9, 1, 1.1, 1.2, 1.3, 1.5]))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"×{v:g}"))
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("odds of an OP delta, with title-only, year and topic held fixed (log scale)")
    save_transparent(fig, OUT, "3_adjusted")


def by_year(years: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(left=0.1, right=0.96, top=0.86, bottom=0.13)
    for shift, s in zip((-0.1, 0, 0.1), ROWS):
        rows = sorted((r for r in years if r["style"] == s), key=lambda r: r["year"])
        x = [r["year"] + shift for r in rows]
        filled = s != "balanced"
        ax.errorbar(x, [r["rate"] for r in rows], yerr=[[r["rate"] - r["lo"] for r in rows], [r["hi"] - r["rate"] for r in rows]],
                    color=COLOR[s], lw=3 if filled else 2, marker="o", ms=10 if filled else 9, mfc=COLOR[s] if filled else "white",
                    mec=COLOR[s], mew=1.8, elinewidth=1.5, capsize=0, zorder=3)
    ax.set_xticks(range(2013, 2018))
    ax.set_xlim(2012.6, 2017.4)
    ax.set_ylim(bottom=0)
    percent(ax, "y")
    ax.set_ylabel("posts where the OP awarded a delta")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    legend(fig, 0.12, 0.94, "more hedges", lw=3, ms=11, color=BLUE)
    legend(fig, 0.3, 0.94, "same number", lw=2, ms=10, color=SLATE, mfc="white", mec=SLATE, mew=1.8)
    legend(fig, 0.47, 0.94, "more certainty words", lw=3, ms=11, color=ORANGE)
    save_transparent(fig, OUT, "4_by_year")


def main():
    setup(OUT)
    groups = {(r["lexicon"], r["measure"], r["group"]): r for r in read(data_path("q3", "delta_by_group.csv"))}
    gaps = {(r["lexicon"], r["comparison"]): r for r in read(data_path("q3", "style_gap.csv"))}
    glm = {(r["lexicon"], r["term"]): r for r in read(data_path("q3", "glm.csv"))}
    years = read(data_path("q3", "delta_by_year.csv"))
    with plt.rc_context(TRANSPARENT_STYLE):
        style_gap(groups, gaps)
        dose_response(groups)
        adjusted(glm)
        by_year(years)


if __name__ == "__main__":
    main()