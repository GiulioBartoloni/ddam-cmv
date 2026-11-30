from pyspark.ml import Pipeline
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from sparknlp.annotator import BGEEmbeddings
from sparknlp.base import DocumentAssembler, EmbeddingsFinisher

MODEL = "bge_small_en_v1.5"
MAX_TOKENS = 512

# Define the pipeline using the SparkNLP library
def embedding_pipeline() -> Pipeline:
    return Pipeline(stages=[
        DocumentAssembler().setInputCol("post_text").setOutputCol("document"),
        BGEEmbeddings.pretrained(MODEL, "en").setInputCols(["document"]).setOutputCol("bge")
        .setMaxSentenceLength(MAX_TOKENS),
        EmbeddingsFinisher().setInputCols(["bge"]).setOutputCols(["vectors"]).setOutputAsVector(True),
    ])

# Run the embedding pipeline and output results
def embed_posts(posts: DataFrame) -> DataFrame:
    # fit learns nothing here: every stage is pretrained or fixed, so the 2017 posts don't leak into the vectors
    out =embedding_pipeline().fit(posts).transform(posts)
    return out.select("post_id", "split", F.try_element_at("vectors", F.lit(1)).alias("features"))
