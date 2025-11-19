"""Word frequency estimation on a large corpus using PySpark.

This script is based on my coursework, where I explored
how word frequency distributions from smaller samples compare to those
from the full corpus, and how frequency-of-frequencies statistics can
motivate Good-Turing discounting.
"""

from collections import Counter
from typing import List

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, lower, regexp_replace, split, explode


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

CORPUS_PATH = "hdfs://localhost:9000/AssignmentDatasets/COCA_English_Corpora.txt"
SAMPLE_SIZES: List[int] = [1_000, 10_000, 100_000]
RANDOM_SEED = 42


def create_spark() -> SparkSession:
    return (
        SparkSession.builder
        .appName("Word-Frequency")
        .getOrCreate()
    )


def load_and_tokenise(spark: SparkSession):
    df = spark.read.text(CORPUS_PATH)

    df = df.withColumn(
        "clean_line",
        lower(regexp_replace(col("value"), "[^a-zA-Z ]", " ")),
    )

    words = (
        df.select(explode(split(col("clean_line"), " ")).alias("word"))
        .filter(col("word") != "")
    )

    return words


def compute_global_counts(words_df):
    global_counts = (
        words_df.groupBy("word")
        .count()
        .withColumnRenamed("count", "freq")
    )
    return global_counts


def sample_tokens(words_df, n_tokens: int):
    # Sample at the row level; ensure reproducibility with seed
    sampled = words_df.sample(withReplacement=False, fraction=0.1, seed=RANDOM_SEED)
    # If you want a more precise n_tokens sample, you could collect + slice,
    # but that may not be feasible with truly massive data; here we keep it simple.
    return sampled.limit(n_tokens)


def good_turing_frequency_of_frequencies(sample_df):
    # Collect counts to driver (reasonable only for demonstration / smaller subsets)
    counts_list = [row["count"] for row in sample_df.groupBy("word").count().collect()]
    freq_of_freq = Counter(counts_list)
    return freq_of_freq


def main():
    spark = create_spark()

    try:
        words_df = load_and_tokenise(spark)

        # Global frequency counts
        global_counts = compute_global_counts(words_df)
        print("Total unique words (global):", global_counts.count())

        for size in SAMPLE_SIZES:
            print(f"\n--- Sample size: {size} tokens ---")
            subset = sample_tokens(words_df, size)

            subset_counts = subset.groupBy("word").count()
            print("Unique words in sample:", subset_counts.count())

            # Example: show top 10 words in sample
            print("Top 10 words in sample:")
            for row in subset_counts.orderBy(col("count").desc()).limit(10).collect():
                print(f"  {row['word']}: {row['count']}")

            # Good-Turing style frequency-of-frequencies
            freq_of_freq = good_turing_frequency_of_frequencies(subset_counts)
            print("Frequency-of-frequencies (first 10 sorted by count):")
            for k in sorted(freq_of_freq.keys())[:10]:
                print(f"  Count {k}: {freq_of_freq[k]} types")

        print("\nDone. You can extend this script to compute more detailed statistics or plots.")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
