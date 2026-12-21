
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path("data/processed")
INSPECTION = BASE / "full_corpus_inspection"
COMPARISON = INSPECTION / "c3_c4_comparison"

METADATA_FILE = BASE / "full_corpus_embedding_metadata.csv"
EMBEDDINGS_FILE = BASE / "full_corpus_embeddings.npy"

C3_FILE = INSPECTION / "c3_secondary_clustering" / "c3_subclustered_articles.csv"
C4_FILE = INSPECTION / "c4_secondary_clustering" / "c4_subclustered_articles.csv"

BATCH_SIZE = 128

print("Loading data...")

metadata = pd.read_csv(METADATA_FILE)
c3 = pd.read_csv(C3_FILE)
c4 = pd.read_csv(C4_FILE)

embeddings = np.load(EMBEDDINGS_FILE, mmap_mode="r")

link_to_index = pd.Series(
    np.arange(len(metadata)),
    index=metadata["link"]
)

results = []

def analyze_within_cluster(df, name):

    indices = df["link"].map(link_to_index)

    assert indices.notna().all(), f"Missing embeddings in {name}"

    indices = indices.to_numpy(dtype=int)

    vectors = np.asarray(
        embeddings[indices],
        dtype=np.float32
    )

    best_scores = np.full(
        len(indices),
        -np.inf,
        dtype=np.float32
    )

    print(f"\nAnalyzing within-{name} similarities...")

    for start in range(0, len(vectors), BATCH_SIZE):

        end = min(start + BATCH_SIZE, len(vectors))

        similarities = vectors[start:end] @ vectors.T

        # Exclude each article's similarity with itself.
        for local_row, global_row in enumerate(range(start, end)):
            similarities[local_row, global_row] = -np.inf

        best_scores[start:end] = similarities.max(axis=1)

        if start % 1024 == 0:
            print(f"Processed {end:,} of {len(vectors):,}")

    output = df[["link", "title_original", "subcluster"]].copy()

    output["within_cluster_best_similarity"] = best_scores
    output["primary_cluster"] = name

    results.append(output)

    return output


c3_results = analyze_within_cluster(c3, "C3")
c4_results = analyze_within_cluster(c4, "C4")

# Load previously calculated cross-cluster nearest matches.
c3_cross = pd.read_csv(
    COMPARISON / "c3_article_nearest_c4_match.csv"
)

c4_cross = pd.read_csv(
    COMPARISON / "c4_article_nearest_c3_match.csv"
)

# Compare each article's best match within its own primary
# cluster against its best match in the other primary cluster.

c3_comparison = c3_results.merge(
    c3_cross[["c3_link", "cosine_similarity"]],
    left_on="link",
    right_on="c3_link",
    validate="one_to_one"
)

c4_comparison = c4_results.merge(
    c4_cross[["c4_link", "cosine_similarity"]],
    left_on="link",
    right_on="c4_link",
    validate="one_to_one"
)

c3_comparison = c3_comparison.rename(
    columns={"cosine_similarity": "cross_cluster_best_similarity"}
)

c4_comparison = c4_comparison.rename(
    columns={"cosine_similarity": "cross_cluster_best_similarity"}
)

combined = pd.concat(
    [c3_comparison, c4_comparison],
    ignore_index=True
)

combined["cross_minus_within"] = (
    combined["cross_cluster_best_similarity"]
    - combined["within_cluster_best_similarity"]
)

combined["cross_match_at_least_as_strong"] = (
    combined["cross_cluster_best_similarity"]
    >= combined["within_cluster_best_similarity"]
)

combined.to_csv(
    COMPARISON / "within_vs_cross_cluster_article_comparison.csv",
    index=False
)

print("\n" + "=" * 70)
print("WITHIN-CLUSTER VS CROSS-CLUSTER COMPARISON")
print("=" * 70)

for name, df in [
    ("C3", c3_comparison),
    ("C4", c4_comparison)
]:

    print(f"\n{name}")

    print("\nWithin-cluster nearest match:")
    print(
        df["within_cluster_best_similarity"]
        .describe(percentiles=[.25, .50, .75, .90, .95, .99])
        .round(4)
    )

    print("\nCross-cluster nearest match:")
    print(
        df["cross_cluster_best_similarity"]
        .describe(percentiles=[.25, .50, .75, .90, .95, .99])
        .round(4)
    )

    print(
        "\nCross-cluster match at least as strong as "
        "within-cluster match:",
        f"{df['cross_match_at_least_as_strong'].mean():.2%}"
    )

    print(
        "Mean cross-minus-within difference:",
        round(df["cross_minus_within"].mean(), 4)
    )

print("\n" + "=" * 70)
print("RESULTS BY SECONDARY SUBCLUSTER")
print("=" * 70)

subcluster_summary = (
    combined
    .groupby(["primary_cluster", "subcluster"])
    .agg(
        articles=("link", "count"),
        mean_within=("within_cluster_best_similarity", "mean"),
        mean_cross=("cross_cluster_best_similarity", "mean"),
        cross_at_least_as_strong=(
            "cross_match_at_least_as_strong",
            "mean"
        )
    )
    .reset_index()
)

print(subcluster_summary.round(4).to_string(index=False))

subcluster_summary.to_csv(
    COMPARISON / "within_vs_cross_cluster_subcluster_summary.csv",
    index=False
)

print("\nSaved results to:", COMPARISON)
