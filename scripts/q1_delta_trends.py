import os
from decimal import Decimal, ROUND_HALF_UP
from math import hypot

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from pyspark.sql import functions as F

from cmv.config import data_path, get_spark
from cmv.quality import write_rows

YEARS = list(range(2013, 2018))
EXPECTED_TOPICS = 12


def round_pct(value: float | None) -> float | None:
    if value is None:
        return None
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def build_comparison(spark) -> tuple[list[dict], list[str]]:
    # create a table with one row per topic and year. Each row contains the number of posts, number of deltas,
    # the delta rate, the difference of delta rate from yearly average, from the previous year and from the 2013 baseline.
    # the difference is calculated in percentage points. The function also returns a list with all the topics
    openness = spark.read.parquet(data_path("parquet", "openness", "posts")).select(
        "post_id", "year", "op_delta"
    )
    topic_map = (
        spark.read.option("header", True)
        .option("inferSchema", True)
        .csv("config/u1_post_topic.csv")
        .select("post_id", "broad_topic")
    )

    duplicate_posts = openness.groupBy("post_id").count().where(F.col("count") > 1).limit(1).count()
    duplicate_mappings = topic_map.groupBy("post_id").count().where(F.col("count") > 1).limit(1).count()
    if duplicate_posts:
        raise ValueError("The openness dataset contains duplicate post_id values.")
    if duplicate_mappings:
        raise ValueError("The topic map contains duplicate post_id values.")

    joined = openness.join(topic_map, on="post_id", how="left")
    unmatched = joined.where(F.col("broad_topic").isNull()).count()
    missing_labels = joined.where(F.col("op_delta").isNull()).count()
    if unmatched:
        raise ValueError(f"{unmatched:,} openness posts have no topic mapping.")
    if missing_labels:
        raise ValueError(f"{missing_labels:,} openness posts have no op_delta label.")
    # the topic rate and the yearly average rate is calculated using the eligible posts from the openness dataset
    topic_rows = (
        joined.groupBy("year", "broad_topic")
        .agg(
            F.count("*").alias("topic_posts"),
            F.sum(F.col("op_delta").cast("long")).alias("topic_deltas"),
            F.avg(F.col("op_delta").cast("double")).alias("topic_rate"),
        )
        .collect()
    )
    year_rows = (
        joined.groupBy("year")
        .agg(
            F.count("*").alias("year_posts"),
            F.sum(F.col("op_delta").cast("long")).alias("year_deltas"),
            F.avg(F.col("op_delta").cast("double")).alias("year_rate"),
        )
        .collect()
    )

    years = sorted(int(row.year) for row in year_rows)
    if years != YEARS:
        raise ValueError(f"Expected data for years {YEARS}, found {years}.")
    topics = sorted({row.broad_topic for row in topic_rows})
    if len(topics) != EXPECTED_TOPICS:
        raise ValueError(f"Expected {EXPECTED_TOPICS} broad topics, found {len(topics)}.")

    by_topic_year = {(int(row.year), row.broad_topic): row for row in topic_rows}
    by_year = {int(row.year): row for row in year_rows}
    comparison = []
    for year in YEARS:
        annual = by_year[year]
        for topic in topics:
            row = by_topic_year.get((year, topic))
            rate = (
                float(row.topic_rate)
                if row is not None and row.topic_rate is not None
                else None
            )
            previous = by_topic_year.get((year - 1, topic))
            previous_rate = (
                float(previous.topic_rate)
                if previous is not None and previous.topic_rate is not None
                else None
            )
            baseline = by_topic_year.get((YEARS[0], topic))
            baseline_rate = (
                float(baseline.topic_rate)
                if baseline is not None and baseline.topic_rate is not None
                else None
            )
            annual_rate = float(annual.year_rate)

            comparison.append({
                "year": year,
                "broad_topic": topic,
                "topic_posts": int(row.topic_posts) if row is not None else 0,
                "topic_deltas": int(row.topic_deltas or 0) if row is not None else 0,
                "topic_rate_pct": round_pct(rate * 100 if rate is not None else None),
                "year_posts": int(annual.year_posts),
                "year_deltas": int(annual.year_deltas or 0),
                "year_rate_pct": round_pct(annual_rate * 100),
                "difference_vs_year_avg_pp": round_pct(
                    (rate - annual_rate) * 100 if rate is not None else None
                ),
                "change_vs_previous_year_pp": round_pct(
                    (rate - previous_rate) * 100
                    if rate is not None and previous_rate is not None
                    else None
                ),
                "change_vs_2013_pp": round_pct(
                    (rate - baseline_rate) * 100
                    if rate is not None and baseline_rate is not None
                    else None
                ),
            })

    return comparison, topics


def build_transitions(comparison: list[dict], topics: list[str]) -> list[dict]:
    # create a table of year-to-year transitions for each topic, including the change in topic share and delta rate
    by_topic_year = {
        (row["broad_topic"], row["year"]): row
        for row in comparison
    }
    transitions = []
    for year in YEARS[1:]:
        for topic in topics:
            current = by_topic_year[topic, year]
            previous = by_topic_year[topic, year - 1]
            #the topic share is the percentage of posts in that topic relative to all posts in that year
            share = current["topic_posts"] / current["year_posts"] * 100
            previous_share = previous["topic_posts"] / previous["year_posts"] * 100
            transitions.append({
                "year": year,
                "transition": f"{year - 1}-{year}",
                "broad_topic": topic,
                "topic_share_pct": round_pct(share),
                "previous_topic_share_pct": round_pct(previous_share),
                "topic_share_change_pp": round_pct(share - previous_share),
                "topic_rate_pct": current["topic_rate_pct"],
                "previous_topic_rate_pct": previous["topic_rate_pct"],
                "change_vs_previous_year_pp": current["change_vs_previous_year_pp"],
            })

    expected_rows = len(topics) * (len(YEARS) - 1)
    if len(transitions) != expected_rows:
        raise ValueError(f"Expected {expected_rows} transitions, found {len(transitions)}.")
    return transitions


def plot_heatmap(comparison: list[dict], topics: list[str], path: str) -> None:
    # create a heatmap to highlight the delta rate of each topic by year
    years = YEARS
    values = {(r["broad_topic"], r["year"]): r["topic_rate_pct"] for r in comparison}
    matrix = np.array([
        [values[topic, year] if values[topic, year] is not None else np.nan for year in years]
        for topic in topics
    ])

    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad("#d9d9d9")
    fig, ax = plt.subplots(figsize=(12, max(6, len(topics) * 0.55)))
    image = ax.imshow(np.ma.masked_invalid(matrix), aspect="auto", cmap=cmap, vmin=0, vmax=100)
    ax.set_xticks(range(len(years)), years)
    ax.set_yticks(range(len(topics)), topics)
    ax.set_xlabel("Year")
    ax.set_ylabel("Broad topic")
    ax.set_title("OP delta rate by topic and year")

    for row_index, topic in enumerate(topics):
        for col_index, year in enumerate(years):
            value = values[topic, year]
            label = "n/a" if value is None else f"{value:.1f}%"
            color = "black" if value is None or value < 55 else "white"
            ax.text(col_index, row_index, label, ha="center", va="center", color=color)

    fig.colorbar(image, ax=ax, label="Posts with OP delta (%)")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_topic_lines(comparison: list[dict], topics: list[str], path: str) -> None:
    # create a line chart for each topic to compare its delta rate with the yearly average delta rate
    by_topic_year = {(r["broad_topic"], r["year"]): r for r in comparison}
    all_rates = [
        r[key]
        for r in comparison
        for key in ("topic_rate_pct", "year_rate_pct")
        if r[key] is not None
    ]
    y_max = min(100, max(5, int(np.ceil(max(all_rates) / 5) * 5)))
    ncols = 4
    nrows = int(np.ceil(len(topics) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 10), sharex=True, sharey=True)
    axes = np.asarray(axes).ravel()

    for ax, topic in zip(axes, topics):
        topic_rates = [by_topic_year[topic, year]["topic_rate_pct"] for year in YEARS]
        annual_rates = [by_topic_year[topic, year]["year_rate_pct"] for year in YEARS]
        ax.plot(YEARS, topic_rates, marker="o", label="Topic")
        ax.plot(YEARS, annual_rates, marker="o", linestyle="--", color="darkorange",
                label="Yearly average")
        ax.set_title(topic, fontsize=10)
        ax.set_ylim(0, y_max)
        ax.set_xticks(YEARS)
        ax.grid(True, alpha=0.3)

    for ax in axes[len(topics):]:
        ax.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.supxlabel("Year")
    fig.supylabel("OP delta rate (%)")
    fig.suptitle("OP delta rate by topic over time", y=1.02)
    fig.tight_layout(rect=[0.03, 0.03, 1, 0.93])
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_2013_2017_change(comparison: list[dict], path: str) -> None:
    # create a bar chart showing the change in delta rate from 2013 to 2017 for each topic
    rows = sorted(
        [r for r in comparison if r["year"] == 2017 and r["change_vs_2013_pp"] is not None],
        key=lambda r: r["change_vs_2013_pp"],
    )
    if not rows:
        raise ValueError("No 2017 changes from the 2013 baseline are available.")

    labels = [r["broad_topic"] for r in rows]
    values = [r["change_vs_2013_pp"] for r in rows]
    fig, ax = plt.subplots(figsize=(12, 7))
    positions = np.arange(len(rows))
    ax.barh(positions, values, color="#4c78a8")
    ax.set_yticks(positions, labels)
    low, high = min(0, min(values)), max(0, max(values))
    span = max(high - low, 0.1)
    padding = span * 0.025

    for position, value in zip(positions, values):
        ax.text(value + (padding if value >= 0 else -padding), position,
                f"{value:+.2f} pp", va="center",
                ha="left" if value >= 0 else "right")

    ax.set_xlim(low - padding * 5 if low < 0 else 0, high + padding * 5)
    ax.set_xlabel("Change in OP delta rate, 2013 to 2017 (percentage points)")
    ax.set_title("OP delta rate change by topic, 2013 to 2017")
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_share_delta_scatter(transitions: list[dict], path: str) -> None:
    # create a scatter plot to compare the change in delta rate with the change in topic share for each year-to-year transition
    observations = [
        {
            "year": row["year"],
            "transition": row["transition"],
            "topic": row["broad_topic"],
            "x": row["topic_share_change_pp"],
            "y": row["change_vs_previous_year_pp"],
        }
        for row in transitions
        if row["topic_share_change_pp"] is not None
        and row["change_vs_previous_year_pp"] is not None
    ]
    if len(observations) != EXPECTED_TOPICS * (len(YEARS) - 1):
        raise ValueError(f"Expected 48 scatter observations, found {len(observations)}.")

    transition_names = [f"{year - 1}-{year}" for year in YEARS[1:]]
    colors = dict(zip(transition_names, plt.get_cmap("tab10").colors))
    fig, ax = plt.subplots(figsize=(13, 9))
    for transition in transition_names:
        points = [p for p in observations if p["transition"] == transition]
        ax.scatter(
            [p["x"] for p in points],
            [p["y"] for p in points],
            label=transition,
            color=colors[transition],
            s=65,
            alpha=0.85,
            edgecolor="white",
            linewidth=0.6,
        )

    x_span = max(p["x"] for p in observations) - min(p["x"] for p in observations)
    y_span = max(p["y"] for p in observations) - min(p["y"] for p in observations)
    x_scale, y_scale = x_span or 1, y_span or 1
    isolation = []
    for i, point in enumerate(observations):
        # normalize the distances by each axis span
        nearest = min(
            hypot((point["x"] - other["x"]) / x_scale, (point["y"] - other["y"]) / y_scale)
            for j, other in enumerate(observations) if i != j
        )
        isolation.append((nearest, point))
    # for readability, we label the 6 most isolated points, plus the most isolated point in each quadrant if not already labeled
    labeled = [point for _, point in sorted(isolation, key=lambda item: item[0], reverse=True)[:6]]
    quadrants = [
        lambda point: point["x"] < 0 and point["y"] > 0,
        lambda point: point["x"] > 0 and point["y"] > 0,
        lambda point: point["x"] < 0 and point["y"] < 0,
        lambda point: point["x"] > 0 and point["y"] < 0,
    ]
    for in_quadrant in quadrants:
        candidates = [(distance, point) for distance, point in isolation if in_quadrant(point)]
        if candidates:
            point = max(candidates, key=lambda item: item[0])[1]
            if point not in labeled:
                labeled.append(point)

    for point in labeled:
        ax.annotate(
            f'{point["topic"]} ({point["transition"]})',
            (point["x"], point["y"]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8,
        )

    ax.axhline(0, color="gray", linewidth=0.9, linestyle="--")
    ax.axvline(0, color="gray", linewidth=0.9, linestyle="--")
    ax.set_xlabel("Year-to-year change in topic share (percentage points)")
    ax.set_ylabel("Year-to-year change in OP delta rate (percentage points)")
    ax.set_title("Topic-share changes vs. OP delta-rate changes")
    ax.legend(title="Transition", frameon=False)
    ax.grid(True, linestyle=":", alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def build_ranks(comparison: list[dict], topics: list[str]) -> dict[tuple[str, int], float]:
    # build the yearly ranks of each topic by delta rate for the bump chart
    ranks = {}
    for year in YEARS:
        rows = sorted(
            [r for r in comparison if r["year"] == year],
            key=lambda r: r["topic_rate_pct"],
            reverse=True,
        )
        position = 1
        index = 0
        while index < len(rows):
            end = index + 1
            while end < len(rows) and rows[end]["topic_rate_pct"] == rows[index]["topic_rate_pct"]:
                end += 1
            average_rank = (position + position + (end - index) - 1) / 2
            for row in rows[index:end]:
                ranks[row["broad_topic"], year] = average_rank
            position += end - index
            index = end

    if len(ranks) != len(topics) * len(YEARS):
        raise ValueError("Could not rank every topic in every year.")
    return ranks


def draw_bump_chart(ax, topics: list[str], ranks: dict[tuple[str, int], float], focus: str | None = None,) -> None:
    palette = plt.get_cmap("tab20").colors
    colors = {topic: palette[i] for i, topic in enumerate(topics)}
    draw_order = [topic for topic in topics if topic != focus]
    if focus is not None:
        draw_order.append(focus)

    for topic in draw_order:
        values = [ranks[topic, year] for year in YEARS]
        highlighted = focus is None or topic == focus
        color = "#e66100" if topic == focus == "Internet and Reddit" else colors[topic]
        alpha = 1.0 if highlighted else 0.18
        ax.plot(
            YEARS,
            values,
            marker="o",
            markersize=5 if highlighted else 4,
            linewidth=3 if focus == topic else 1.7,
            color=color,
            alpha=alpha,
            zorder=3 if topic == focus else 1,
        )
        for year, rank in ((YEARS[0], values[0]), (YEARS[-1], values[-1])):
            ax.annotate(
                topic,
                (year, rank),
                xytext=(-7 if year == YEARS[0] else 7, 0),
                textcoords="offset points",
                ha="right" if year == YEARS[0] else "left",
                va="center",
                fontsize=9 if topic == focus else 8,
                fontweight="bold" if topic == focus else "normal",
                color=color,
                alpha=1.0 if highlighted else 0.3,
            )

    ax.set_xticks(YEARS)
    ax.set_yticks(range(1, EXPECTED_TOPICS + 1))
    ax.set_ylim(EXPECTED_TOPICS + 0.5, 0.5)
    ax.set_xlim(YEARS[0] - 0.9, YEARS[-1] + 0.9)
    ax.set_xlabel("Year")
    ax.set_ylabel("Rank (1 = highest delta rate)")
    title = "Topic rankings by delta rate, 2013–2017"
    if focus is not None:
        title += f"\nHighlighted: {focus}"
    ax.set_title(title)
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_bump_charts(topics: list[str], ranks: dict[tuple[str, int], float], output_dir: str,) -> None:
    # create a bump chart plus 3 more figures highlighting interesting patterns
    fig, ax = plt.subplots(figsize=(16, 9))
    draw_bump_chart(ax, topics, ranks)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "delta_rate_rankings.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)

    focus_topics = [
        "Identity and discrimination",
        "Internet and Reddit",
        "Politics and elections",
    ]
    missing = set(focus_topics) - set(topics)
    if missing:
        raise ValueError(f"Focused bump-chart topics are missing: {sorted(missing)}")
    filenames = {
        "Identity and discrimination": "delta_rate_rankings_identity_and_discrimination.png",
        "Internet and Reddit": "delta_rate_rankings_internet_and_reddit.png",
        "Politics and elections": "delta_rate_rankings_politics_and_elections.png",
    }
    for focus in focus_topics:
        fig, ax = plt.subplots(figsize=(16, 9))
        draw_bump_chart(ax, topics, ranks, focus)
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, filenames[focus]), dpi=180, bbox_inches="tight")
        plt.close(fig)


def main():
    spark = get_spark("q1_delta_trends")
    output_dir = data_path("q1")
    os.makedirs(output_dir, exist_ok=True)

    # create the comparison and transitions tables and write them to CSV files
    try:
        comparison, topics = build_comparison(spark)
    finally:
        spark.stop()
    transitions = build_transitions(comparison, topics)
    rates_header = [
        "year", "broad_topic", "topic_posts", "topic_deltas", "topic_rate_pct",
        "year_posts", "year_deltas", "year_rate_pct", "difference_vs_year_avg_pp",
        "change_vs_previous_year_pp", "change_vs_2013_pp",
    ]
    write_rows(
        os.path.join(output_dir, "topic_year_rates.csv"),
        rates_header,
        [tuple(row[key] for key in rates_header) for row in comparison],
    )
    transition_header = [
        "year", "transition", "broad_topic", "topic_share_pct",
        "previous_topic_share_pct", "topic_share_change_pp", "topic_rate_pct",
        "previous_topic_rate_pct", "change_vs_previous_year_pp",
    ]
    write_rows(
        os.path.join(output_dir, "topic_year_transitions.csv"),
        transition_header,
        [tuple(row[key] for key in transition_header) for row in transitions],
    )

    plot_heatmap(comparison, topics, os.path.join(output_dir, "delta_rate_heatmap.png"))
    plot_topic_lines(comparison, topics, os.path.join(output_dir, "delta_rates_by_topic.png"))
    plot_2013_2017_change(comparison, os.path.join(output_dir, "delta_rate_change_2013_2017.png"))
    plot_share_delta_scatter(transitions, os.path.join(output_dir, "topic_share_delta_rate_changes.png"))
    ranks = build_ranks(comparison, topics)
    plot_bump_charts(topics, ranks, output_dir)

    print(f"topics: {len(topics)}, years: {len(YEARS)}, topic-year rows: {len(comparison)}")
    print(f"year-to-year transitions: {len(transitions)}")
    print(f"outputs: {output_dir}")


if __name__ == "__main__":
    main()
