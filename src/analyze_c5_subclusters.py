
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path("data/processed")

INPUT = (
    BASE / "full_corpus_inspection"
    / "c5_secondary_clustering"
    / "c5_subclustered_articles.csv"
)

METADATA = BASE / "full_corpus_embedding_metadata.csv"
EMBEDDINGS = BASE / "full_corpus_embeddings.npy"

OUTPUT = (
    BASE / "full_corpus_inspection"
    / "c5_secondary_clustering"
    / "validation"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

print("Loading C5 articles...")
df = pd.read_csv(INPUT)

print("Loading embedding metadata...")
metadata = pd.read_csv(METADATA)

positions = pd.Series(
    np.arange(len(metadata)),
    index=metadata["link"]
)

mapped = df["link"].map(positions)

if mapped.isna().any():
    raise ValueError("Some C5 articles have no embedding.")

print("Loading embeddings...")
embeddings = np.load(EMBEDDINGS, mmap_mode="r")

X = np.asarray(
    embeddings[mapped.to_numpy(dtype=int)],
    dtype=np.float32
)

# --------------------------------------------------
# COHESION
# --------------------------------------------------

print("\nCalculating subcluster cohesion...")

cohesion = []

for cluster in sorted(df["subcluster"].unique()):

    mask = df["subcluster"].to_numpy() == cluster
    vectors = X[mask]

    centroid = vectors.mean(axis=0)
    centroid = centroid / np.linalg.norm(centroid)

    similarities = vectors @ centroid

    cohesion.append({
        "subcluster": cluster,
        "article_count": len(vectors),
        "mean_centroid_similarity": similarities.mean(),
        "median_centroid_similarity": np.median(similarities),
        "std_centroid_similarity": similarities.std()
    })

cohesion_df = pd.DataFrame(cohesion)

cohesion_df.to_csv(
    OUTPUT / "c5_cohesion.csv",
    index=False
)

# --------------------------------------------------
# CATEGORY DISTRIBUTION
# --------------------------------------------------

print("\nCalculating category distributions...")

categories = (
    df.groupby(["subcluster", "category"])
    .size()
    .reset_index(name="article_count")
)

categories["percentage"] = (
    categories["article_count"]
    / categories.groupby("subcluster")[
        "article_count"
    ].transform("sum")
    * 100
)

categories = categories.sort_values(
    ["subcluster", "article_count"],
    ascending=[True, False]
)

categories.to_csv(
    OUTPUT / "c5_category_distribution.csv",
    index=False
)

# --------------------------------------------------
# YEARLY DISTRIBUTION
# --------------------------------------------------

print("\nCalculating yearly distributions...")

df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["year"] = df["date"].dt.year

yearly = (
    df.groupby(["year", "subcluster"])
    .size()
    .unstack(fill_value=0)
)

yearly_shares = yearly.div(
    yearly.sum(axis=1),
    axis=0
) * 100

yearly.to_csv(
    OUTPUT / "c5_yearly_counts.csv"
)

yearly_shares.to_csv(
    OUTPUT / "c5_yearly_shares.csv"
)

# --------------------------------------------------
# PRINT RESULTS
# --------------------------------------------------

print("\n" + "=" * 65)
print("C5 COHESION")
print("=" * 65)

print(cohesion_df.round(4).to_string(index=False))

print("\n" + "=" * 65)
print("TOP 10 CATEGORIES PER SUBCLUSTER")
print("=" * 65)

for cluster in sorted(df["subcluster"].unique()):

    print(f"\nC5.{cluster}")

    subset = categories[
        categories["subcluster"] == cluster
    ].head(10)

    print(
        subset[
            ["category", "article_count", "percentage"]
        ].round(2).to_string(index=False)
    )

print("\n" + "=" * 65)
print("YEARLY ARTICLE COUNTS")
print("=" * 65)

print(yearly.to_string())

print("\n" + "=" * 65)
print("YEARLY SHARES (%)")
print("=" * 65)

print(yearly_shares.round(1).to_string())

print("\nFiles saved to:", OUTPUT)
