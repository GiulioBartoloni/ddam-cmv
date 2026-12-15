import os

from cmv.certainty import MAIN
from cmv.config import data_path
from cmv.plots import read

STYLES = [("hedging", "More hedges than certainty words"), ("balanced", "Equal numbers"), ("certain", "More certainty words than hedges")]
MAIN_TERMS = [("hedge_rate", "Hedge words (+1 SD)"), ("certain_rate", "Certainty words (+1 SD)"),
              ("log_words", "Post length (+1 SD of log words)"), ("title_only", "Title only")]


def markdown_table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def points(x: float) -> str:
    return f"{100 * x:+.1f}".replace("-", "−")


def p_value(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def main():
    summary = read(data_path("q3", "lexicon_summary.csv"))
    terms = read(data_path("q3", "lexicon_terms.csv"))
    groups = {(r["lexicon"], r["measure"], r["group"]): r for r in read(data_path("q3", "delta_by_group.csv"))}
    gaps = read(data_path("q3", "style_gap.csv"))
    glm = {(r["lexicon"], r["term"]): r for r in read(data_path("q3", "glm.csv"))}

    def rate(g: dict) -> str:
        return f"{pct(g['rate'])} [{pct(g['lo'])}, {pct(g['hi'])}]"

    def odds(m: dict) -> str:
        return f"{m['odds_ratio']:.2f} [{m['or_lo']:.2f}, {m['or_hi']:.2f}]"

    def top(key: str, n: int = 10) -> list[dict]:
        return [t for t in terms if t["list"] == key][:n]

    tables = {
        "Table 1. What Hyland's lexicon finds": markdown_table(
            ["Kind of word", "Terms in the list", "Mean per 100 words", "Posts with at least one"],
            [[r["kind"], f"{r['n_terms']:.0f}", f"{r['mean_per_100_words']:.2f}", pct(r["share_posts_with_any"])]
             for r in summary]),
        "Table 2. The ten most frequent terms of Hyland's lists": markdown_table(
            ["Hedge", "Matches", "Posts", "Booster", "Matches", "Posts"],
            [[h["term"], f"{h['n_matches']:,.0f}", f"{h['n_posts']:,.0f}", b["term"], f"{b['n_matches']:,.0f}", f"{b['n_posts']:,.0f}"]
             for h, b in zip(top("hyland_hedges"), top("hyland_boosters"))]),
        "Table 3. Delta rate by writing style of the OP's post": markdown_table(
            ["Style", "Posts", "Delta rate [95% interval]"],
            [[label, f"{groups[MAIN, 'style', s]['posts']:,.0f}", rate(groups[MAIN, "style", s])]
             for s, label in STYLES]),
        "Table 4. Differences between styles, in percentage points": markdown_table(
            ["Comparison", "Difference [95% interval]"],
            [[r["comparison"], f"{points(r['diff'])} [{points(r['lo'])}, {points(r['hi'])}]"] for r in gaps]),
        "Table 5. Delta rate by how many hedge words / certainty words the post has": markdown_table(
            ["Kind of word", "Level", "Posts", "Delta rate [95% interval]"],
            [[kind, level, f"{groups[MAIN, measure, level]['posts']:,.0f}", rate(groups[MAIN, measure, level])]
             for kind, measure in [("Hedge", "hedge_level"), ("Certainty", "certain_level")] for level in ("none", "low", "high")]),
        "Table 6. Logistic regression of the OP delta (odds ratios per +1 SD, controlling for title-only, year and broad topic)": markdown_table(
            ["Term", "Odds ratio [95% interval]", "p"],
            [[label, odds(glm[MAIN, t]), p_value(glm[MAIN, t]["p"])] for t, label in MAIN_TERMS]),
    }
    path = data_path("q3", "report_tables.md")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(f"**{title}**\n\n{table}" for title, table in tables.items()) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()