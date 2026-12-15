import csv
from math import exp, sqrt

from pyspark.ml import Pipeline
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.ml.regression import GeneralizedLinearRegression
from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

from cmv.text import WORD as WORD_REGEX

# Q3: do OPs who write with certainty change their minds less than those who hedge?
# The word lists are the hedges and boosters of Hyland (2005, Metadiscourse, appendix), read from config/hyland_lexicon.csv.
# Hyland's "boosters" are the certainty side.
LEXICONS = {
    "full": ("hyland_hedges", "hyland_boosters"),
}
MAIN = "full"

# Rules for words that the book lists but that, as plain words, are mostly not hedges or boosters. They only cut away uses
# that a regex can recognise: the month, "rather than", "about 20" against "talk about it", and the words that two lists share.
# Everything else is left as the book has it, and checked by reading examples (Hyland: every item must be read in its context).
RULES = {
    "about": r"about(?=\s+[\d$£€])",
    "around": r"around(?=\s+[\d$£€])",
    "may": r"may(?!\s+\d)",
    "rather": r"rather(?!\s+than)",
    "certain": r"certain(?!\s+(?:amount|extent|level)\b)",  # "certain extent" is a hedge, "certain" alone a booster
    "doubt": r"(?<!no\s)(?<!beyond\s)(?<!without\s)(?<!without a\s)doubt",  # "no doubt" is a booster, "doubt" alone a hedge
}

WORD = WORD_REGEX.pattern  # the word of cmv.text.count_words, so the length matches the cleaning step (same regex syntax in Java)
STYLES = ["hedging", "balanced", "certain"]
LEVELS = ["none", "low", "high"]


def read_hyland(path: str) -> tuple[list[str], list[str], list[str]]:
    # The hedges and boosters of the book, as typed in the CSV (Word, Category). "rather x" stands for "rather", and
    # "must (possibility)" is the epistemic "must" only, which a regex can't tell from "you must": it is left out and reported
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [(r["Word"].strip().lower(), r["Category"].strip().lower()) for r in csv.DictReader(f)]
    hedges, boosters, left_out = [], [], []
    for word, category in rows:
        if "(" in word:
            left_out.append(word)
            continue
        word = word.removesuffix(" x")
        {"hedge": hedges, "booster": boosters}[category].append(word)
    return hedges, boosters, left_out


def load_lists(path: str) -> dict[str, list[str]]:
    hedges, boosters, _ = read_hyland(path)
    return {"hyland_hedges": hedges, "hyland_boosters": boosters}


def lexicon_pattern(terms: list[str]) -> str:
    # One regex with a capturing group: whole words only, phrases may be split by any whitespace, longest term first.
    # A term with a rule in RULES is matched with that rule
    ordered = sorted(terms, key=len, reverse=True)
    return r"\b(" + "|".join(RULES.get(t, t.replace(" ", r"\s+")) for t in ordered) + r")\b"


def matches(text: Column, terms: list[str]) -> Column:
    # Array with every occurrence of a term in the (lowercased) text: its size is the count, its items are the words
    return F.regexp_extract_all(F.lower(text), F.lit(lexicon_pattern(terms)), F.lit(1))


def style_of(n_hedge: str, n_certain: str) -> Column:
    # Both counts share the same denominator (the post's words), so comparing counts is comparing rates
    return (F.when(F.col(n_hedge) > F.col(n_certain), "hedging")
            .when(F.col(n_hedge) < F.col(n_certain), "certain")
            .otherwise("balanced"))


def with_scores(posts: DataFrame, lists: dict[str, list[str]]) -> DataFrame:
    # posts needs post_text. Adds the words of the post, one count per word list (n_<list>) and, for the lexicon, the rates per
    # 100 words (hedge_rate_<lexicon>, certain_rate_<lexicon>) and the style (style_<lexicon>)
    out = posts.withColumn("n_words", F.regexp_count("post_text", F.lit(WORD)))
    for key, terms in lists.items():
        out = out.withColumn(f"n_{key}", F.size(matches(F.col("post_text"), terms)))
    out = out.withColumn("log_words", F.log(F.col("n_words").cast("double")))
    for name, (hedges, certain) in LEXICONS.items():
        out = (out.withColumn(f"hedge_rate_{name}", 100 * F.try_divide(F.col(f"n_{hedges}"), F.col("n_words")))
               .withColumn(f"certain_rate_{name}", 100 * F.try_divide(F.col(f"n_{certain}"), F.col("n_words")))
               .withColumn(f"style_{name}", style_of(f"n_{hedges}", f"n_{certain}")))
    return out


def term_table(posts: DataFrame, key: str, terms: list[str]) -> list[tuple]:
    # How often each term occurs, and in how many posts: the check that the list measures what we want
    found = (posts.select("post_id", F.explode(matches(F.col("post_text"), terms)).alias("term"))
             .withColumn("term", F.regexp_replace("term", r"\s+", " ")))  # a phrase split by a line break or two spaces is the same term
    rows = found.groupBy("term").agg(F.count("*").alias("n_matches"), F.count_distinct("post_id").alias("n_posts")).collect()
    return [(key, r.term, r.n_matches, r.n_posts) for r in sorted(rows, key=lambda r: -r.n_matches)]


def positive_median(posts: DataFrame, col: str) -> float:
    # Cut between "low" and "high": the median of the posts that have at least one match (ties at 0 can't split a quantile)
    return posts.where(F.col(col) > 0).approxQuantile(col, [0.5], 0.001)[0]


def with_levels(posts: DataFrame, hedge_col: str, certain_col: str, hedge_cut: float, certain_cut: float) -> DataFrame:
    def level(col: str, cut: float) -> Column:
        return F.when(F.col(col) == 0, "none").when(F.col(col) <= cut, "low").otherwise("high")

    return posts.withColumn("hedge_level", level(hedge_col, hedge_cut)).withColumn("certain_level", level(certain_col, certain_cut))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    # Wilson interval of a proportion: stays inside [0, 1] and is fine for small groups
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def group_rates(posts: DataFrame, *keys: str) -> list[dict]:
    # Delta rate per group: posts, posts with an OP delta, the rate and its Wilson interval
    rows = posts.groupBy(*keys).agg(
        F.count("*").alias("posts"), F.sum(F.col("op_delta").cast("int")).alias("deltas")).collect()
    out = []
    for r in rows:
        lo, hi = wilson(r.deltas, r.posts)
        out.append({**{k: r[k] for k in keys}, "posts": r.posts, "deltas": r.deltas, "rate": r.deltas / r.posts, "lo": lo, "hi": hi})
    return out


def gap(a: dict, b: dict, z: float = 1.96) -> tuple[float, float, float]:
    # Difference of two delta rates (a minus b) with its normal-approximation interval: thousands of posts per group
    diff = a["rate"] - b["rate"]
    se = sqrt(a["rate"] * (1 - a["rate"]) / a["posts"] + b["rate"] * (1 - b["rate"]) / b["posts"])
    return diff, diff - z * se, diff + z * se


# The continuous predictors are standardised, so their odds ratios are "per one standard deviation"
CONTINUOUS = ["hedge_rate", "certain_rate", "log_words"]
CATEGORICAL = ["year_cat", "broad_topic"]


def adjusted_model(posts: DataFrame, hedge_col: str, certain_col: str) -> list[dict]:
    # Logistic regression of the OP delta on the two rates (the columns given), controlling for length, title-only, year and broad topic.
    # n_comments and was_edited are left out on purpose: both happen after (and because of) the discussion.
    data = (posts.withColumn("hedge_rate", F.col(hedge_col)).withColumn("certain_rate", F.col(certain_col))
            .withColumn("label", F.col("op_delta").cast("double"))
            .withColumn("title_only_num", F.col("title_only").cast("double"))
            .withColumn("year_cat", F.col("year").cast("string")))
    indexer = StringIndexer(inputCols=CATEGORICAL, outputCols=[f"{c}_idx" for c in CATEGORICAL], handleInvalid="error")
    pipeline = Pipeline(stages=[
        VectorAssembler(inputCols=CONTINUOUS, outputCol="continuous_raw"),
        StandardScaler(inputCol="continuous_raw", outputCol="continuous", withMean=True, withStd=True),
        indexer,
        OneHotEncoder(inputCols=[f"{c}_idx" for c in CATEGORICAL], outputCols=[f"{c}_vec" for c in CATEGORICAL]),  # drops the last level
        VectorAssembler(inputCols=["continuous", "title_only_num", *[f"{c}_vec" for c in CATEGORICAL]], outputCol="features"),
    ])
    prepared = pipeline.fit(data)
    fitted = prepared.transform(data)
    model = GeneralizedLinearRegression(family="binomial", link="logit", labelCol="label", featuresCol="features",
                                        regParam=0.0, maxIter=50).fit(fitted)
    levels = prepared.stages[2].labelsArray  # one list of levels per categorical column, most frequent first
    names = [*CONTINUOUS, "title_only"] + [f"{c}={lab}" for c, labs in zip(CATEGORICAL, levels) for lab in labs[:-1]]
    s = model.summary
    coefficients = [*model.coefficients.toArray(), model.intercept]  # the summary lists the intercept last
    terms = [*names, "intercept"]
    return [{"term": t, "coef": b, "se": se, "p": p, "odds_ratio": exp(b), "or_lo": exp(b - 1.96 * se), "or_hi": exp(b + 1.96 * se)}
            for t, b, se, p in zip(terms, coefficients, s.coefficientStandardErrors, s.pValues)]