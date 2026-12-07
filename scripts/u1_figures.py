import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker
from matplotlib.patches import Rectangle

from cmv.config import data_path
from cmv.plots import CREAM, GRID, NAVY, ORANGE, RULE, SIZE, SLATE, STYLE, TINT, read, save, setup

# Plotting only: everything here reads small CSVs written by the U1 scripts (under 50 rows each)
OUT = data_path("u1", "figures")


def legend_box(fig, x: float, y: float, label: str, **patch) -> None:
    fig.patches.append(Rectangle((x - 0.012, y - 0.018), 0.024, 0.036, transform=fig.transFigure, lw=0, **patch))
    fig.text(x + 0.02, y, label, va="center", fontsize=14, color=SLATE)


def topic_map(counts: dict, topics: dict, order: list, focus: str) -> None:
    # Each broad topic as one bar of its share of all posts, cut into its clusters (largest first); on the right, one of them (focus) split into its clusters
    total = sum(counts.values())
    share = {b: 100 * sum(n for c, n in counts.items() if topics[c]["broad_topic"] == b) / total for b in order}
    fig = plt.figure(figsize=SIZE)
    ax = fig.add_axes((0.27, 0.04, 0.33, 0.84))
    for i, b in enumerate(order):
        x = 0
        for c in sorted([c for c in topics if topics[c]["broad_topic"] == b], key=lambda c: -counts[c]):
            w = 100 * counts[c] / total
            ax.barh(i, w, left=x, height=0.64, color=ORANGE if b == focus else SLATE, edgecolor=CREAM, lw=1.5)
            x += w
        ax.text(share[b] + 0.25, i, f"{share[b]:.1f}%", va="center", fontsize=15, fontweight="bold", color=NAVY)
        print(f"  {b:33} {share[b]:4.1f}%")
    ax.set_yticks(range(len(order)), order, fontsize=15, color=NAVY)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(0, 16.5)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    # The focus topic's clusters on the same scale and rows around its bar, so they add up to it
    f = order.index(focus)
    members = sorted([c for c in topics if topics[c]["broad_topic"] == focus], key=lambda c: -counts[c])
    ax2 = fig.add_axes((0.66, 0.04, 0.32, 0.84), sharey=ax)
    rows = [f - 1 + j for j in range(len(members))]
    for y, c in zip(rows, members):
        w = 100 * counts[c] / total
        ax2.barh(y, w, height=0.64, color=ORANGE, lw=0)
        ax2.text(w + 0.25, y, f"{w:.1f}%", va="center", fontsize=15, fontweight="bold", color=NAVY)
        ax2.text(w + 2.3, y, topics[c]["name"], va="center", fontsize=15, color=NAVY)
    ax2.set_xlim(0, 12)
    ax2.axis("off")
    # Bracket from the focus bar to its clusters
    ax2.plot([-0.8, -0.8], [rows[0], rows[-1]], color=RULE, lw=1.5, clip_on=False)
    for y in rows:
        ax2.plot([-0.8, -0.3], [y, y], color=RULE, lw=1.5, clip_on=False)
    # and the line from the focus bar's label, moved from the left axes' data units to the right axes' ones
    start = ax2.transData.inverted().transform(ax.transData.transform((share[focus] + 2.6, f)))[0]
    ax2.plot([start, -0.8], [f, f], color=RULE, lw=1.5, clip_on=False)
    fig.text(0.272, 0.93, "share of all posts, 2013 to 2017", fontsize=14, color=SLATE, va="center")
    fig.text(0.66, 0.93, f"{focus}, by cluster", fontsize=14, color=SLATE, va="center")
    save(fig, OUT, "1_topic_map")


def choice(grid: list[dict], random_sil: float) -> None:
    # Mean silhouette over the 3 seeds per k, with the seeds' range as a band
    ks = sorted({int(r["k"]) for r in grid})
    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(left=0.1, right=0.8, top=0.93, bottom=0.13)
    ax.axvspan(24, 41, color=TINT, alpha=0.5, lw=0, zorder=0)
    ax.text(32.5, 0.055, "k range set\nbefore the grid", ha="center", va="center", fontsize=13, color=SLATE)
    ax.axhline(0, color=SLATE, lw=1, zorder=1)
    for alg, filled in [("kmeans", True), ("bisecting", False)]:
        sil = [[r["silhouette"] for r in grid if r["algorithm"] == alg and int(r["k"]) == k] for k in ks]
        mean = [np.mean(s) for s in sil]
        col = ORANGE if filled else SLATE
        # The seeds' range (min to max) as a light band around the line
        ax.fill_between(ks, [min(s) for s in sil], [max(s) for s in sil], color=col, alpha=0.25, lw=0, zorder=2)
        ax.plot(ks, mean, color=col, lw=3 if filled else 2, marker="o", ms=10 if filled else 9,
                mfc=col if filled else CREAM, mec=col, mew=1.8, zorder=3)
        ax.text(52.6, mean[-1], "K-means" if filled else "bisecting K-means", va="center", fontsize=15,
                color=NAVY if filled else SLATE, fontweight="bold" if filled else "normal")
        print(f"  {alg:10} " + " ".join(f"k{k}={m:.4f}" for k, m in zip(ks, mean)))
    best = np.mean([r["silhouette"] for r in grid if r["algorithm"] == "kmeans" and int(r["k"]) == 35])
    ax.plot(35, best, "o", ms=17, color=ORANGE, zorder=4)
    ax.annotate(f"chosen: k = 35\n{best:.3f}", (35, best), xytext=(0, 20), textcoords="offset points", ha="center",
                va="bottom", fontsize=15, fontweight="bold", color=NAVY, linespacing=1.15)
    # Random clusters were scored at k = 35 only, so one point, and a bracket for the gap between it and ours
    ax.plot(35, random_sil, "D", ms=9, color=SLATE, zorder=4)
    ax.text(36.4, random_sil, f"random clusters: {random_sil:.3f}".replace("-", "−"), va="center", fontsize=14, color=SLATE)
    ax.plot([35.9, 35.9], [random_sil, best], color=NAVY, lw=1.5, zorder=3)
    for y in (random_sil, best):
        ax.plot([35.5, 35.9], [y, y], color=NAVY, lw=1.5, zorder=3)
    ax.text(36.4, 0.012, f"+{best - random_sil:.3f}\nover random", ha="left", va="center", fontsize=14, fontweight="bold",
            color=NAVY, linespacing=1.15)
    ax.set_xticks(ks)
    ax.set_xlim(13, 52)
    ax.set_ylim(-0.02, 0.1)
    ax.set_xlabel("number of clusters k")
    ax.set_ylabel("silhouette (cosine)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    save(fig, OUT, "2_why_kmeans_35")


def election_check(base: dict) -> None:
    # Share of the 1,054 Election-flair training posts caught by the top cluster, then by the second one
    rows = [("chosen", "Our clusters\n(K-means, k = 35)"), ("other_algorithm", "Bisecting K-means\n(same embeddings)"),
            ("tfidf", "K-means on word\ncounts (TF-IDF)"), ("random", "Random clusters\n(same sizes)")]
    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(left=0.23, right=0.95, top=0.84, bottom=0.14)
    for i, (key, _) in enumerate(rows):
        r = base[key]
        col = ORANGE if key == "chosen" else SLATE
        t1, t2 = 100 * r["top1"], 100 * r["top2"]
        ax.barh(i, t1, height=0.56, color=col, lw=0)
        ax.barh(i, t2 - t1, left=t1, height=0.56, color=col, alpha=0.4, lw=0)
        ax.text(t2 + 1, i, f"{t2:.0f}%", va="center", fontsize=17, fontweight="bold", color=NAVY)
        ax.text(t1 - 0.6, i, f"{t1:.0f}%", ha="right", va="center", fontsize=12, fontweight="bold", color=CREAM)
        print(f"  {key:16} top1 {t1:.1f}%  top2 {t2:.1f}%  lift x{r['lift1']:.2f}")
    ax.set_yticks(range(len(rows)), [r[1] for r in rows], fontsize=15, color=NAVY, linespacing=1.2)
    ax.set_ylim(len(rows) - 0.5, -0.6)
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel("share of posts with election flair (2016)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    legend_box(fig, 0.24, 0.92, "top cluster", color=SLATE)
    legend_box(fig, 0.4, 0.92, "second cluster", color=SLATE, alpha=0.4)
    save(fig, OUT, "3_election_check")


def main():
    setup(OUT)
    topics = {int(r["cluster"]): r for r in read("config/u1_topics.csv")}
    counts = {int(r["cluster"]): int(r["posts"]) for r in read(data_path("u1", "cluster_sizes.csv"))}
    # Broad topics from the largest to the smallest share of all posts
    broad = {t["broad_topic"] for t in topics.values()}
    order = sorted(broad, key=lambda b: -sum(n for c, n in counts.items() if topics[c]["broad_topic"] == b))
    base = {r["partition"]: r for r in read(data_path("u1", "baselines.csv"))}
    with plt.rc_context(STYLE):
        topic_map(counts, topics, order, "Politics and elections")
        choice(read(data_path("u1", "grid.csv")), base["random"]["silhouette"])
        election_check(base)


if __name__ == "__main__":
    main()
