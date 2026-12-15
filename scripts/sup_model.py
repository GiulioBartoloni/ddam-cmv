import csv
import re
import sys
import os

from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import (RegexTokenizer, StopWordsRemover, NGram, CountVectorizer,
                                CountVectorizerModel, IDF, VectorAssembler)
from pyspark.ml.classification import (LogisticRegression, RandomForestClassifier,
                                       DecisionTreeClassifier, NaiveBayes)
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array

TABLE = "data/parquet/supervised/subthreads_k3"
SAMPLE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
LEXICON = sys.argv[2] if len(sys.argv) > 2 else "data/q3/lexicon_terms.csv"
OUT_DIR = "data/supervised"
os.makedirs(OUT_DIR, exist_ok=True)
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 42
SUFFIX = ("" if SAMPLE >= 1.0 else "_quick") + ("" if SEED == 42 else "_s%d" % SEED)
VOCAB = 5000          # unigrams kept by the CountVectorizer
MIN_DF = 20           # an unigram must appear in at least 20 sub-threads of the training set
USE_BIGRAMS = True
VOCAB_BI = 3000       # bigrams kept (built BEFORE stop-word removal, so "you don't" survives)
MIN_DF_BI = 50
MULT_GRID = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25, 1.5]
CLASSES = [0.0, 1.0, 2.0]
NAMES = {0.0: "neither", 1.0: "delta", 2.0: "rule 2"}

spark = (SparkSession.builder.appName("sup_model")
         .config("spark.driver.memory", "6g")
         .config("spark.sql.shuffle.partitions", "48")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

lines = []


def say(s=""):
    print(s)
    lines.append(s)


#Hyland lexicon (from Q3)
hedges, boosters = [], []
with open(LEXICON, encoding="utf-8", newline="") as fh:
    for r in csv.DictReader(fh):
        term = r["term"].strip().lower()
        if not term:
            continue
        (hedges if "hedge" in r["list"] else boosters).append(term)


def lexicon_regex(terms):
    # longest terms first, so that "in my opinion" wins over "in"; whole words only
    terms = sorted(set(terms), key=len, reverse=True)
    return r"\b(?:" + "|".join(re.escape(t) for t in terms) + r")\b"


RE_HEDGE = lexicon_regex(hedges)
RE_BOOST = lexicon_regex(boosters)

#data
df = spark.read.parquet(TABLE)
if SAMPLE < 1.0:
    df = df.filter(F.abs(F.hash("post_id")) % 100 < int(100 * SAMPLE))

df = df.withColumn("text_clean",
                   F.regexp_replace(F.regexp_replace(F.lower(F.col("text")), r"https?://\S+", " "),
                                    r"&gt;|&lt;|&amp;", " "))
# Hyland hedge / booster counts and rates per 100 words
df = (df.withColumn("n_words", F.greatest(F.regexp_count("text_clean", F.lit(r"[a-z']+")), F.lit(1)))
        .withColumn("n_hedge", F.regexp_count("text_clean", F.lit(RE_HEDGE)))
        .withColumn("n_booster", F.regexp_count("text_clean", F.lit(RE_BOOST)))
        .withColumn("hedge_rate", 100.0 * F.col("n_hedge") / F.col("n_words"))
        .withColumn("booster_rate", 100.0 * F.col("n_booster") / F.col("n_words")))

# log1p on the skewed ones (the trees do not care, LR does); hour and weekday as sin / cos
for col in ["t2_h", "t3_h", "gap_h", "root_rank", "n_chars", "n_questions", "n_urls",
            "n_hedge", "n_booster"]:
    df = df.withColumn(col, F.log1p(F.col(col)))
two_pi = 2.0 * 3.141592653589793
df = (df.withColumn("hour_sin", F.sin(F.col("root_hour") * two_pi / 24.0))
        .withColumn("hour_cos", F.cos(F.col("root_hour") * two_pi / 24.0))
        .withColumn("dow_sin", F.sin(F.col("root_dow") * two_pi / 7.0))
        .withColumn("dow_cos", F.cos(F.col("root_dow") * two_pi / 7.0)))

A_COLS = ["t2_h", "t3_h", "gap_h", "n_authors", "n_op", "n_mod", "max_depth",
          "op_replied_to_root", "root_author_replied", "n_direct_replies",
          "root_is_mod", "root_rank", "hour_sin", "hour_cos", "dow_sin", "dow_cos"]
T_NUM = ["n_chars", "n_questions", "n_urls", "n_hedge", "n_booster", "hedge_rate", "booster_rate"]

train = df.filter(F.col("split") == "train").cache()
val = df.filter(F.col("split") == "val").cache()
test = df.filter(F.col("split") == "test").cache()
dev = df.filter(F.col("split").isin("train", "val")).cache()

say("Supervised models, k = 3" + ("   [QUICK RUN, %.0f%% of the posts]" % (100 * SAMPLE) if SAMPLE < 1 else ""))
say("")
say("== data")
prev = {}
for name, d in [("train", train), ("val", val), ("test", test)]:
    cnt = dict((r["label"], r["count"]) for r in d.groupBy("label").count().collect())
    n = sum(cnt.values())
    prev[name] = dict((c, cnt.get(c, 0) / n) for c in CLASSES)
    say("  %-5s %7d rows   neither %.1f%%  delta %.1f%%  rule 2 %.1f%%" %
        (name, n, 100 * prev[name][0.0], 100 * prev[name][1.0], 100 * prev[name][2.0]))
say("  PR-AUC of a random scorer = the class share (delta: val %.3f, test %.3f | rule 2: val %.3f, test %.3f)" %
    (prev["val"][1.0], prev["test"][1.0], prev["val"][2.0], prev["test"][2.0]))
say("  Hyland lexicon: %d hedges, %d boosters (from %s)" % (len(set(hedges)), len(set(boosters)), LEXICON))
say("")


def with_weights(d):
    """class weight = N / (3 * N_class), computed on the data the model is fitted on"""
    cnt = dict((r["label"], r["count"]) for r in d.groupBy("label").count().collect())
    n = sum(cnt.values())
    w = F.lit(1.0)
    for c in CLASSES:
        w = F.when(F.col("label") == c, n / (3.0 * cnt[c])).otherwise(w)
    return d.withColumn("w", w)


#features
def feature_stages(cfg):
    stages, cols = [], []
    if cfg in ("A", "AT"):
        cols += A_COLS
    if cfg in ("T", "AT"):
        stages += [RegexTokenizer(inputCol="text_clean", outputCol="tok", pattern="[a-z']+",
                                  gaps=False, minTokenLength=2),
                   StopWordsRemover(inputCol="tok", outputCol="tok2"),
                   CountVectorizer(inputCol="tok2", outputCol="tf", vocabSize=VOCAB, minDF=MIN_DF),
                   IDF(inputCol="tf", outputCol="tfidf")]
        cols += ["tfidf"]
        if USE_BIGRAMS:
            stages += [NGram(n=2, inputCol="tok", outputCol="bi"),
                       CountVectorizer(inputCol="bi", outputCol="bi_tf", vocabSize=VOCAB_BI,
                                       minDF=MIN_DF_BI),
                       IDF(inputCol="bi_tf", outputCol="bi_tfidf")]
            cols += ["bi_tfidf"]
        cols += T_NUM
    stages.append(VectorAssembler(inputCols=cols, outputCol="features"))
    return stages


#estimators
def make_lr(regParam):
    return LogisticRegression(featuresCol="features", labelCol="label", weightCol="w",
                              family="multinomial", maxIter=50, regParam=regParam,
                              elasticNetParam=0.0)


def make_rf(maxDepth, numTrees):
    return RandomForestClassifier(featuresCol="features", labelCol="label", weightCol="w",
                                  maxDepth=maxDepth, numTrees=numTrees, seed=SEED)


def make_baseline(cfg):
    if cfg == "T":
        return NaiveBayes(featuresCol="features", labelCol="label", weightCol="w",
                          modelType="multinomial", smoothing=1.0)
    return DecisionTreeClassifier(featuresCol="features", labelCol="label", weightCol="w",
                                  maxDepth=2, seed=SEED)


GRIDS = {
    "LR": [dict(regParam=r) for r in [1e-4, 1e-3, 1e-2, 1e-1]],
    "RF": [dict(maxDepth=d, numTrees=n) for d in [6, 10] for n in [50, 100]],
}
MAKERS = {"LR": make_lr, "RF": make_rf}


#evaluation
def evaluate(pred):
    """per-class precision / recall / F1, macro-F1, PR-AUC of delta and rule 2 (if probabilities)"""
    conf = dict(((r["label"], r["prediction"]), r["count"])
                for r in pred.groupBy("label", "prediction").count().collect())
    out = {"conf": conf}
    f1s = []
    for c in CLASSES:
        tp = conf.get((c, c), 0)
        fp = sum(conf.get((o, c), 0) for o in CLASSES if o != c)
        fn = sum(conf.get((c, o), 0) for o in CLASSES if o != c)
        p = tp / (tp + fp) if tp + fp > 0 else 0.0
        r = tp / (tp + fn) if tp + fn > 0 else 0.0
        f = 2 * p * r / (p + r) if p + r > 0 else 0.0
        out["p%s" % c] = p
        out["r%s" % c] = r
        out["f1_%s" % c] = f
        f1s.append(f)
    out["macro_f1"] = sum(f1s) / 3.0
    for c in [1.0, 2.0]:
        if "probability" in pred.columns:
            sc = pred.select(vector_to_array(F.col("probability"))[int(c)].alias("score"),
                             (F.col("label") == c).cast("double").alias("y"))
            ev = BinaryClassificationEvaluator(rawPredictionCol="score", labelCol="y",
                                               metricName="areaUnderPR")
            out["prauc_%s" % c] = ev.evaluate(sc)
        else:
            out["prauc_%s" % c] = None
    if out["prauc_1.0"] is not None:
        out["prauc_mean"] = (out["prauc_1.0"] + out["prauc_2.0"]) / 2.0
        # lift over a random scorer (whose PR-AUC is the class share on the validation set)
        out["lift_mean"] = (out["prauc_1.0"] / prev["val"][1.0] + out["prauc_2.0"] / prev["val"][2.0]) / 2.0
    else:
        out["prauc_mean"] = None
        out["lift_mean"] = None
    return out


def fmt(x):
    return "   -  " if x is None else "%.3f" % x


HEADER = "%-4s %-15s | macroF1 | F1 neither | F1 delta | F1 rule2 | PRAUC delta | PRAUC rule2"


def row(cfg, model, m):
    return "%-4s %-15s |  %s  |   %s    |  %s   |  %s   |   %s     |   %s" % (
        cfg, model, fmt(m["macro_f1"]), fmt(m["f1_0.0"]), fmt(m["f1_1.0"]), fmt(m["f1_2.0"]),
        fmt(m["prauc_1.0"]), fmt(m["prauc_2.0"]))


#decision multipliers
def apply_multipliers(pred, m1, m2):
    """prediction = argmax of (p0, m1 * p1, m2 * p2)"""
    p = vector_to_array(F.col("probability"))
    s0, s1, s2 = p[0], p[1] * m1, p[2] * m2
    return pred.withColumn("prediction",
                           F.when((s1 >= s0) & (s1 >= s2), 1.0)
                            .when((s2 > s0) & (s2 > s1), 2.0)
                            .otherwise(0.0))


def tune_multipliers(pred):
    """grid search of (m1, m2) maximising macro-F1 on the validation predictions (plain Python on
    the collected probabilities of the validation set: 3 numbers per sub-thread)"""
    data = [(r["label"], r["p"][0], r["p"][1], r["p"][2]) for r in
            pred.select("label", vector_to_array(F.col("probability")).alias("p")).collect()]
    best = (-1.0, 1.0, 1.0)
    for m1 in MULT_GRID:
        for m2 in MULT_GRID:
            tp = [0, 0, 0]
            fp = [0, 0, 0]
            fn = [0, 0, 0]
            for y, a, b, c in data:
                s1, s2 = b * m1, c * m2
                if s1 >= a and s1 >= s2:
                    pr = 1
                elif s2 > a and s2 > s1:
                    pr = 2
                else:
                    pr = 0
                y = int(y)
                if pr == y:
                    tp[y] += 1
                else:
                    fp[pr] += 1
                    fn[y] += 1
            f = 0.0
            for k in range(3):
                d = 2 * tp[k] + fp[k] + fn[k]
                f += (2 * tp[k] / d) if d > 0 else 0.0
            f /= 3.0
            if f > best[0]:
                best = (f, m1, m2)
    return best[1], best[2], best[0]


#baselines without a model
def predict_majority(d, train_prior):
    major = max(train_prior, key=train_prior.get)
    return d.withColumn("prediction", F.lit(major))


def predict_random(d, train_prior):
    r = F.rand(SEED)
    p0, p1 = train_prior[0.0], train_prior[1.0]
    return d.withColumn("prediction", F.when(r < p0, 0.0).when(r < p0 + p1, 1.0).otherwise(2.0))


train_prior = prev["train"]
results = []        # (phase, config, model, params, metrics)


def record(phase, cfg, model, params, m):
    results.append((phase, cfg, model, params, m))


#tuning: fit on train, score on validation
say("== tuning  (fit on train, score on validation, selection = mean lift of PR-AUC over a random scorer)")
tw = with_weights(train)
best = {}           # (cfg, algo) -> params
best_model = {}     # (cfg, algo) -> model fitted on train
mult = {}           # (cfg, algo) -> (m1, m2)
fm_train = {}       # cfg -> feature pipeline fitted on train
for cfg in ["A", "T", "AT"]:
    fm = Pipeline(stages=feature_stages(cfg)).fit(tw)
    fm_train[cfg] = fm
    tr = fm.transform(tw).select("label", "w", "features").cache()
    va = fm.transform(val).select("label", "features").cache()
    n_feat = tr.first()["features"].size
    say("  config %s: %d features" % (cfg, n_feat))

    record("val", cfg, "majority", {}, evaluate(predict_majority(va, train_prior)))
    record("val", cfg, "random", {}, evaluate(predict_random(va, train_prior)))
    record("val", cfg, "simple", {}, evaluate(make_baseline(cfg).fit(tr).transform(va)))

    for algo in ["LR", "RF"]:
        scored = []
        for params in GRIDS[algo]:
            model = MAKERS[algo](**params).fit(tr)
            m = evaluate(model.transform(va))
            record("val", cfg, algo, params, m)
            scored.append((m["lift_mean"], params, model))
            say("    %-2s %-28s  val lift %.2f  (PR-AUC mean %.3f)   macro-F1 %.3f" %
                (algo, str(params), m["lift_mean"], m["prauc_mean"], m["macro_f1"]))
        top = max(scored, key=lambda t: t[0])
        best[(cfg, algo)], best_model[(cfg, algo)] = top[1], top[2]
        say("    -> best %s: %s" % (algo, best[(cfg, algo)]))
        # decision multipliers for the selected model, tuned on validation
        va_pred = best_model[(cfg, algo)].transform(va)
        m1, m2, f = tune_multipliers(va_pred)
        mult[(cfg, algo)] = (m1, m2)
        say("    -> multipliers on validation: delta x%.2f, rule 2 x%.2f  (macro-F1 %.3f)" % (m1, m2, f))
        record("val", cfg, algo + " + mult", {"mult": (m1, m2)},
               evaluate(apply_multipliers(va_pred, m1, m2)))
    tr.unpersist()
    va.unpersist()
say("")

#test: scored once on test
say("== final models on the test set (2017)")
dw = with_weights(dev)
test_conf = {}
importance_A = None
top_words = {}
for cfg in ["A", "T", "AT"]:
    # (a) refitted on train + validation, plain argmax
    fm = Pipeline(stages=feature_stages(cfg)).fit(dw)
    dtr = fm.transform(dw).select("label", "w", "features").cache()
    te = fm.transform(test).select("label", "features").cache()

    record("test", cfg, "majority", {}, evaluate(predict_majority(te, train_prior)))
    record("test", cfg, "random", {}, evaluate(predict_random(te, train_prior)))
    record("test", cfg, "simple", {}, evaluate(make_baseline(cfg).fit(dtr).transform(te)))

    for algo in ["LR", "RF"]:
        model = MAKERS[algo](**best[(cfg, algo)]).fit(dtr)
        m = evaluate(model.transform(te))
        record("test", cfg, algo, best[(cfg, algo)], m)
        test_conf[(cfg, algo)] = m["conf"]
        if algo == "RF" and cfg == "A":
            importance_A = sorted(zip(A_COLS, model.featureImportances.toArray()),
                                  key=lambda t: -t[1])
        if algo == "LR" and cfg == "T":
            cvs = [s for s in fm.stages if isinstance(s, CountVectorizerModel)]
            names = list(cvs[0].vocabulary) + (list(cvs[1].vocabulary) if USE_BIGRAMS else [])
            coef = model.coefficientMatrix.toArray()
            for c in [1, 2]:
                order = sorted(range(len(names)), key=lambda i: -coef[c][i])
                top_words[c] = ([names[i] for i in order[:15]], [names[i] for i in order[-15:]])
    dtr.unpersist()
    te.unpersist()

    # (b) fitted on train only: plain argmax and tuned multipliers (the multipliers were tuned on
    #     the validation predictions of exactly these models)
    te_tr = fm_train[cfg].transform(test).select("label", "features").cache()
    for algo in ["LR", "RF"]:
        pred = best_model[(cfg, algo)].transform(te_tr)
        m_arg = evaluate(pred)
        record("test", cfg, algo + " train-only", best[(cfg, algo)], m_arg)
        test_conf[(cfg, algo + " train-only")] = m_arg["conf"]
        m1, m2 = mult[(cfg, algo)]
        m_mul = evaluate(apply_multipliers(pred, m1, m2))
        record("test", cfg, algo + " + mult", {"mult": (m1, m2)}, m_mul)
        test_conf[(cfg, algo + " + mult")] = m_mul["conf"]
    te_tr.unpersist()
say("")


#report
def table(phase):
    out = [HEADER % ("cfg", "model")]
    for ph, cfg, model, params, m in results:
        # on validation only the best candidate of each algorithm is shown (the full grid is in the log and the csv)
        if ph == phase and (model not in ("LR", "RF") or params == best[(cfg, model)]):
            out.append(row(cfg, model, m))
    return out


say("== validation (2016), fitted on train   ('+ mult' rows are tuned on this very set: optimistic)")
for s in table("val"):
    say(s)
say("")
say("== test (2017)   'LR' / 'RF' = refitted on train + validation, argmax;")
say("   'train-only' = fitted on train, argmax;  '+ mult' = fitted on train, multipliers tuned on validation")
say("   (majority = always 'neither'; random = train proportions; simple = depth-2 tree on A and AT, Naive Bayes on T)")
for s in table("test"):
    say(s)
say("")

say("== best hyper-parameters and decision multipliers")
for (cfg, algo), p in sorted(best.items()):
    say("  %-2s %-2s %s   multipliers delta x%.2f, rule 2 x%.2f" % (cfg, algo, p, mult[(cfg, algo)][0], mult[(cfg, algo)][1]))
say("")

say("== confusion matrices on test (rows = true, columns = predicted: neither, delta, rule 2)")
for (cfg, name), conf in sorted(test_conf.items()):
    say("  %s + %s" % (cfg, name))
    for t in CLASSES:
        say("     %-8s %s" % (NAMES[t], "  ".join("%7d" % conf.get((t, p), 0) for p in CLASSES)))
say("")

if importance_A is not None:
    say("== random forest on A: feature importance")
    for name, v in importance_A:
        say("  %-20s %.3f" % (name, v))
    say("")
if top_words:
    say("== logistic regression on T: words / bigrams with the largest and smallest coefficient")
    for c in [1, 2]:
        say("  %s  highest: %s" % (NAMES[float(c)], ", ".join(top_words[c][0])))
        say("  %s  lowest:  %s" % (NAMES[float(c)], ", ".join(top_words[c][1])))
    say("  (coefficients are on the original scale of the TF-IDF features: read them as a hint, not a ranking)")

with open(os.path.join(OUT_DIR, f"sup_results{SUFFIX}.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")

with open(os.path.join(OUT_DIR, f"sup_results{SUFFIX}.csv"), "w", encoding="utf-8", newline="") as fh:
    wr = csv.writer(fh)
    wr.writerow(["phase", "config", "model", "params", "macro_f1", "f1_neither", "f1_delta",
                 "f1_rule2", "prauc_delta", "prauc_rule2", "prauc_mean", "lift_mean"])
    for ph, cfg, model, params, m in results:
        wr.writerow([ph, cfg, model, str(params), m["macro_f1"], m["f1_0.0"], m["f1_1.0"],
                     m["f1_2.0"], m["prauc_1.0"], m["prauc_2.0"], m["prauc_mean"], m["lift_mean"]])

print(f"written {OUT_DIR}/sup_results{SUFFIX}.txt and .csv")
spark.stop()