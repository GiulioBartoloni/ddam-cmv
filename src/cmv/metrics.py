import numpy as np
from pyspark.sql import DataFrame

# Count how many posts fall into each pair of clusters in two different runs 
def contingency(df: DataFrame, a: str, b: str) -> np.ndarray:
    rows = df.groupBy(a, b).count().collect()
    a_labels = sorted({r[0] for r in rows})
    b_labels = sorted({r[1] for r in rows})
    table = np.zeros((len(a_labels), len(b_labels)), dtype=np.int64)
    for r in rows:
        table[a_labels.index(r[0]), b_labels.index(r[1])] = r[2]
    return table

# Number of pairs among x posts: x choose 2 (works on whole numpy arrays at once)
def pairs(x):
    return x * (x - 1) / 2

# Compute how much two runs agree on clusters
def ari(table: np.ndarray) -> float:
    index = pairs(table).sum() #pairs together in both runs
    rows = pairs(table.sum(axis=1)).sum() #pairs together in A
    cols = pairs(table.sum(axis=0)).sum() #pairs together in B
    expected = rows * cols / pairs(table.sum()) #how many pairs chance would give
    return float((index - expected) / ((rows + cols) / 2 - expected)) #(agreement-chance)/(max agreement-chance)
