import csv
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager, ticker
from matplotlib.patches import FancyArrowPatch, Rectangle

from cmv.config import data_path

# Plotting only: everything here reads the small CSVs written by q2_events.py (under 700 rows each),
# so pandas-free matplotlib on the driver is enough and no Spark is needed
SHORT = {20: "Guns", 26: "Police", 34: "2016 election", 31: "Immigration", 25: "Gay and trans rights", 12: "Race"}
WEEKS = range(-8, 9)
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
OUT = data_path("q2", "figures")


def read(name: str) -> list[dict]:
    with open(data_path("q2", name), newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


def mde(row: dict, m: str) -> float:
    # Smallest change (in % of the calm level) found with 80% power at the 5% level: (1.96 + 0.84) standard errors,
    # with the standard error read off the 95% bootstrap interval as its width / 3.92
    return 100 * (1.96 + 0.84) * (row[f"{m}_hi"] - row[f"{m}_lo"]) / 3.92 / row[f"{m}_calm"]


def week_ratios(events: list[dict], weekly: dict) -> np.ndarray:
    # Per event and week, the topic's share of posts (topic / control) over its share in the calm days, as attention;
    # weeks cut by the start or end of the data are NaN
    out = []
    for e in events:
        calm = e["posts_calm"] / e["control_posts_calm"]
        row = []
        for w in WEEKS:
            r = weekly.get((e["cluster"], e["event"], w))
            row.append(r["topic"] / r["control"] / calm if r and r["complete"] == "True" else np.nan)
        out.append(row)
    return np.array(out)


def title(fig, text: str) -> None:
    fig.text(0.045, 0.94, text, fontsize=24, fontweight="bold", color=NAVY, va="top")


def legend(fig, x: float, y: float, label: str, **marker) -> None:
    fig.lines.append(plt.Line2D([x], [y], marker="o", transform=fig.transFigure, **marker))
    fig.text(x + 0.015, y, label, va="center", fontsize=14, color=SLATE)


def times_axis(ax, ticks: list, axis: str = "x") -> None:
    target = ax.xaxis if axis == "x" else ax.yaxis
    target.set_major_locator(ticker.FixedLocator(ticks))
    target.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"×{v:g}"))
    target.set_minor_locator(ticker.NullLocator())


def save(fig, name: str) -> None:
    fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=DPI)
    plt.close(fig)
    print(f"wrote {name}.png")


def main_result(spiking: dict, every: dict) -> None:
    # Every measure as wave / calm on one log axis: attention directly, the DiD as (calm + DiD) / calm
    rows = [("attention", "Posts on the topic\n(share of CMV)"), ("openness", "Openness\n(OP delta rate)"),
            ("hostility", "Hostility\n(Rule-2 removals)"), ("engagement", "Engagement\n(comments per post)")]

    def ratio(row, m):
        if m == "attention":
            return row["attention"], row["attention_lo"], row["attention_hi"]
        b = row[f"{m}_calm"]
        return tuple((b + row[f"{m}{s}"]) / b for s in ("", "_lo", "_hi"))

    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(left=0.23, right=0.95, top=0.76, bottom=0.14)
    title(fig, "Posts multiply; we detect no change in how the topic is discussed")
    ax.axvline(1, color=SLATE, lw=1, zorder=1)
    for i, (m, label) in enumerate(rows):
        if m != "attention":
            band = mde(spiking, m) / 100
            ax.add_patch(Rectangle((1 - band, i - 0.36), 2 * band, 0.72, color=TINT, lw=0, zorder=0))
        for row, dy, filled in [(spiking, -0.1, True), (every, 0.17, False)]:
            est, lo, hi = ratio(row, m)
            ax.plot([lo, hi], [i + dy, i + dy], color=ORANGE if filled else SLATE, lw=4 if filled else 2, solid_capstyle="butt", zorder=2)
            ax.plot(est, i + dy, "o", ms=13 if filled else 10, mfc=ORANGE if filled else CREAM, mec=ORANGE if filled else SLATE,
                    mew=1.8, zorder=3)
            if filled:
                txt = f"×{est:.1f}" if m == "attention" else f"{100 * (est - 1):+.0f}%"
                ax.annotate(txt, (hi, i + dy), xytext=(10, 0), textcoords="offset points", va="center", fontsize=16,
                            fontweight="bold", color=NAVY)
                print(f"  {m:10} ×{est:.2f} [{lo:.2f}, {hi:.2f}]" + ("" if m == "attention" else f", detectable ±{100 * band:.0f}%"))
    ax.set_yticks(range(len(rows)), [r[1] for r in rows], fontsize=15, color=NAVY, linespacing=1.2)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xscale("log")
    ax.set_xlim(0.6, 6)
    times_axis(ax, [0.75, 1, 1.5, 2, 3, 4, 6])
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("wave / calm, relative to other topics (log scale)")
    legend(fig, 0.235, 0.83, "21 spiking events", ms=13, color=ORANGE)
    legend(fig, 0.43, 0.83, "all 39 events", ms=10, mfc=CREAM, mec=SLATE, mew=1.8)
    fig.patches.append(Rectangle((0.6, 0.83 - 0.018), 0.025, 0.036, color=TINT, transform=fig.transFigure))
    fig.text(0.635, 0.83, "too small to detect (80% power)", va="center", fontsize=14, color=SLATE)
    save(fig, "1_main_result")


def wave_shape(events: list[dict], weekly: dict) -> None:
    # Median weekly ratio over the spiking events (with its middle half shaded) and over the others
    spiking = week_ratios([e for e in events if e["spike"] == "True"], weekly)
    med, q1, q3 = np.nanmedian(spiking, axis=0), np.nanpercentile(spiking, 25, axis=0), np.nanpercentile(spiking, 75, axis=0)
    flat = np.nanmedian(week_ratios([e for e in events if e["spike"] != "True"], weekly), axis=0)
    print(f"  week 0 median: ×{med[8]:.1f} spiking, ×{flat[8]:.1f} not spiking")
    weeks = list(WEEKS)
    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(left=0.1, right=0.96, top=0.8, bottom=0.13)
    title(fig, "A spike fades within a month")
    ax.annotate("", xy=(-0.5, 6.3), xytext=(1.5, 6.3), arrowprops=dict(arrowstyle="|-|", color=SLATE, lw=1.4, mutation_scale=6))
    ax.text(0.5, 6.7, "2-week wave", ha="center", va="bottom", fontsize=14, color=SLATE)
    ax.fill_between(weeks, q1, q3, color=ORANGE, alpha=0.16, lw=0, zorder=1)
    ax.axhline(1, color=SLATE, lw=1, zorder=1)
    ax.plot(weeks, med, color=ORANGE, lw=3, marker="o", ms=9, zorder=3)
    ax.plot(weeks, flat, color=SLATE, lw=2, marker="o", ms=8, mfc=CREAM, mec=SLATE, mew=1.8, zorder=2)
    ax.annotate(f"×{med[8]:.1f}", (0, med[8]), xytext=(-14, 0), textcoords="offset points", ha="right", va="center",
                fontsize=16, fontweight="bold", color=NAVY)
    ax.text(2.3, med[10] * 1.25, "21 events that spiked", fontsize=15, color=NAVY, va="bottom")
    ax.text(8.4, 0.6, "18 that did not", ha="right", va="center", fontsize=15, color=SLATE)
    ax.text(-8.3, q3[1] * 1.05, "shaded: middle half of the spiking events", fontsize=13, color=SLATE, va="bottom")
    ax.set_yscale("log")
    ax.set_ylim(0.45, 8)
    times_axis(ax, [0.5, 1, 2, 4, 8], axis="y")
    ax.set_xticks(range(-8, 9, 2))
    ax.set_xlim(-8.6, 8.6)
    ax.set_xlabel("weeks from the event")
    ax.set_ylabel("topic's share of CMV vs calm (log scale)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    save(fig, "2_wave_shape")


def attention_per_event(events: list[dict], order: list) -> None:
    # One dot per event; only the two events listed under two topics are named, since one topic rises and the other doesn't
    named = {(20, "Orlando nightclub shooting"): "Orlando", (25, "Orlando nightclub shooting"): "Orlando",
             (26, "Ferguson shooting"): "Ferguson", (12, "Ferguson shooting"): "Ferguson"}
    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(left=0.2, right=0.96, top=0.76, bottom=0.14)
    title(fig, "News lifts a topic's share of CMV for about half the events")
    ax.axvline(1, color=SLATE, lw=1, zorder=1)
    for y, c in enumerate(order):
        evs = sorted([e for e in events if e["cluster"] == c], key=lambda e: e["attention"])
        # Dots close on the log axis go to alternating offsets, so none hides another
        last, k = -9, 0
        for e in evs:
            lx = np.log(e["attention"])
            k = k + 1 if lx - last < 0.09 else 0
            last = lx
            dy = [0, -0.2, 0.2, -0.38][k % 4]
            spike = e["spike"] == "True"
            ax.plot(e["attention"], y + dy, "o", ms=12, mfc=ORANGE if spike else CREAM, mec=ORANGE if spike else SLATE, mew=1.6, zorder=3)
            if (c, e["event"]) in named:
                ax.annotate(f"{named[c, e['event']]} ×{e['attention']:.1f}", (e["attention"], y + dy), xytext=(-16, 0),
                            textcoords="offset points", ha="right", va="center", fontsize=14, color=NAVY)
        spikes = sum(e["spike"] == "True" for e in evs)
        ax.text(-0.02, y, f"{SHORT[c]}  ", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=16, color=NAVY)
        ax.text(-0.02, y + 0.33, f"{spikes} of {len(evs)} spike  ", transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=12, color=SLATE)
    ax.set_xscale("log")
    ax.set_xlim(0.33, 16)
    times_axis(ax, [0.5, 1, 2, 4, 8, 16])
    ax.set_xlabel("topic share of CMV, wave / calm (log scale)")
    legend(fig, 0.205, 0.83, "spike (95% interval above ×1)", ms=12, color=ORANGE)
    legend(fig, 0.475, 0.83, "no spike", ms=12, mfc=CREAM, mec=SLATE, mew=1.6)
    ax.set_yticks([])
    ax.set_ylim(len(order) - 0.4, -0.6)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    save(fig, "3_attention_per_event")


def topic_share(events: list[dict], order: list) -> None:
    # Each topic's share of all CMV posts, calm days vs waves, over all its events (no selection)
    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(left=0.2, right=0.82, top=0.76, bottom=0.14)
    title(fig, "After an event, its topic takes a bigger share of CMV")
    for i, c in enumerate(order):
        evs = [e for e in events if e["cluster"] == c]
        share = {p: 100 * sum(e[f"posts_{p}"] for e in evs) / sum(e[f"all_posts_{p}"] for e in evs) for p in ("calm", "wave")}
        # Each event as an arrow from its own calm share to its wave share, fanned out below the topic's row
        evs.sort(key=lambda e: e["posts_wave"] / e["all_posts_wave"])
        for j, e in enumerate(evs):
            y = i + 0.1 + 0.38 * j / (len(evs) - 1)
            x0, x1 = (100 * e[f"posts_{p}"] / e[f"all_posts_{p}"] for p in ("calm", "wave"))
            ax.annotate("", xy=(x1, y), xytext=(x0, y), zorder=2,
                        arrowprops=dict(arrowstyle="-|>", color=ORANGE if x1 >= x0 else BLUE, alpha=0.6, lw=1.5,
                                        mutation_scale=10, shrinkA=0, shrinkB=0))
        y = i - 0.12
        ax.plot([share["calm"], share["wave"]], [y, y], color=RULE, lw=4, solid_capstyle="butt", zorder=1)
        ax.plot(share["calm"], y, "o", ms=13, mfc=CREAM, mec=SLATE, mew=2, zorder=3)
        ax.plot(share["wave"], y, "o", ms=14, color=ORANGE, zorder=3)
        # The two values in a column right of the plot, so close pairs don't collide
        for x, txt, ha, kw in [(1.1, f"{share['calm']:.1f}%", "right", {"color": SLATE}), (1.12, "→", "center", {"color": SLATE}),
                               (1.14, f"{share['wave']:.1f}%", "left", {"color": NAVY, "fontweight": "bold"})]:
            ax.text(x, y, txt, transform=ax.get_yaxis_transform(), ha=ha, va="center", fontsize=15, **kw)
        print(f"  {SHORT[c]:22} {share['calm']:.1f}% -> {share['wave']:.1f}%")
    ax.set_yticks([i - 0.12 for i in range(len(order))], [SHORT[c] for c in order], fontsize=16, color=NAVY)
    ax.set_ylim(len(order) - 0.4, -0.6)
    ax.set_xlim(0, 28)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel("share of all CMV posts")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    legend(fig, 0.205, 0.83, "calm weeks", ms=13, mfc=CREAM, mec=SLATE, mew=2)
    legend(fig, 0.34, 0.83, "2 weeks after its events", ms=14, color=ORANGE)
    fig.patches.append(FancyArrowPatch((0.56, 0.83), (0.592, 0.83), arrowstyle="-|>", color=ORANGE, alpha=0.55, lw=1.6,
                                       mutation_scale=11, transform=fig.transFigure))
    fig.text(0.6, 0.83, "one event, calm → after (blue: fell)", va="center", fontsize=14, color=SLATE)
    save(fig, "4_topic_share")


def main():
    for f in ("IBMPlexSans-Regular.ttf", "IBMPlexSans-Bold.ttf"):
        font_manager.fontManager.addfont(os.path.join("config", "fonts", f))
    os.makedirs(OUT, exist_ok=True)
    events = read("per_event.csv")
    spiking = next(r for r in read("per_topic.csv") if r["cluster"] == "all")
    every = next(r for r in read("per_topic_all_events.csv") if r["cluster"] == "all")
    weekly = {(r["cluster"], r["event"], r["week"]): r for r in read("weekly.csv")}
    # Topics from the strongest to the weakest mean attention over their events
    order = sorted(SHORT, key=lambda c: -np.mean([e["attention"] for e in events if e["cluster"] == c]))
    with plt.rc_context(STYLE):
        main_result(spiking, every)
        wave_shape(events, weekly)
        attention_per_event(events, order)
        topic_share(events, order)


if __name__ == "__main__":
    main()
