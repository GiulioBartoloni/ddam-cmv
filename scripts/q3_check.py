from pyspark.sql import functions as F

from cmv.config import data_path, get_spark

spark = get_spark("q3_check")
p = spark.read.parquet(data_path("parquet", "q3", "posts"))
none = (F.col("n_hyland_hedges") + F.col("n_hyland_boosters") == 0)

print("1. Who is in each style? (the 'balanced' group)")
p.groupBy("style_full").agg(
    F.count("*").alias("posts"),
    F.round(F.avg(F.col("title_only").cast("int")), 3).alias("share_title_only"),
    F.percentile_approx("n_words", 0.5).alias("median_words"),
    F.round(F.avg(none.cast("int")), 3).alias("share_no_hedge_no_absolute"),
    F.round(F.avg(F.col("op_delta").cast("int")), 3).alias("delta_rate"),
).show()

print("2. Delta rate by post length")
bins = F.when(F.col("n_words") < 30, "0: <30").when(F.col("n_words") < 100, "1: 30-99") \
        .when(F.col("n_words") < 250, "2: 100-249").otherwise("3: 250+").alias("length")
p.groupBy(bins).agg(
    F.count("*").alias("posts"),
    F.round(F.avg(F.col("op_delta").cast("int")), 3).alias("delta_rate"),
    F.round(F.avg(none.cast("int")), 3).alias("share_no_hedge_no_absolute"),
).orderBy("length").show()