
import numpy as np
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

BASE = Path("data/processed")
INSPECTION = BASE / "full_corpus_inspection"

METADATA_FILE = BASE / "full_corpus_embedding_metadata.csv"
EMBEDDINGS_FILE = BASE / "full_corpus_embeddings.npy"
PRIMARY_FILE = BASE / "full_corpus_clustered_articles.csv"

C3_FILE = INSPECTION / "c3_secondary_clustering" / "c3_subclustered_articles.csv"
C4_FILE = INSPECTION / "c4_secondary_clustering" / "c4_subclustered_articles.csv"

OUTPUT_DIR = INSPECTION / "c3_c4_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 128
TOP_MATCHES = 100

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("\nLoading metadata and cluster assignments...")

metadata = pd.read_csv(METADATA_FILE)
primary = pd.read_csv(PRIMARY_FILE)
c3 = pd.read_csv(C3_FILE)
c4 = pd.read_csv(C4_FILE)

embeddings = np.load(EMBEDDINGS_FILE, mmap_mode="r")

print("Embedding matrix:", embeddings.shape)

# --------------------------------------------------
# VERIFY DATA ALIGNMENT
# --------------------------------------------------

assert len(metadata) == embeddings.shape[0], "Metadata/embedding row mismatch"
assert metadata["link"].is_unique, "Duplicate links in embedding metadata"
assert primary["link"].is_unique, "Duplicate links in primary assignments"
assert c3["link"].is_unique, "Duplicate links in C3 assignments"
assert c4["link"].is_unique, "Duplicate links in C4 assignments"

# Verify primary cluster membership
c3_primary = c3[["link"]].merge(
    primary[["link", "cluster"]],
    on="link",
    how="left",
    validate="one_to_one"
)

c4_primary = c4[["link"]].merge(
    primary[["link", "cluster"]],
    on="link",
    how="left",
    validate="one_to_one"
)

assert c3_primary["cluster"].eq(3).all(), "Unexpected primary cluster in C3"
assert c4_primary["cluster"].eq(4).all(), "Unexpected primary cluster in C4"

# --------------------------------------------------
# MAP ARTICLE LINKS TO EMBEDDING ROWS
# --------------------------------------------------

link_to_index = pd.Series(
    np.arange(len(metadata)),
    index=metadata["link"]
)

c3 = c3.copy()
c4 = c4.copy()

c3["embedding_index"] = c3["link"].map(link_to_index)
c4["embedding_index"] = c4["link"].map(link_to_index)

assert c3["embedding_index"].notna().all(), "Missing C3 embeddings"
assert c4["embedding_index"].notna().all(), "Missing C4 embeddings"

c3["embedding_index"] = c3["embedding_index"].astype(int)
c4["embedding_index"] = c4["embedding_index"].astype(int)

c3 = c3.sort_values("embedding_index").reset_index(drop=True)
c4 = c4.sort_values("embedding_index").reset_index(drop=True)

print("\nC3 articles:", len(c3))
print("C4 articles:", len(c4))

print("\nC3 subcluster sizes:")
print(c3["subcluster"].value_counts().sort_index())

print("\nC4 subcluster sizes:")
print(c4["subcluster"].value_counts().sort_index())

# --------------------------------------------------
# PREPARE EMBEDDINGS
# --------------------------------------------------

c3_indices = c3["embedding_index"].to_numpy()
c4_indices = c4["embedding_index"].to_numpy()

c3_vectors = np.asarray(embeddings[c3_indices], dtype=np.float32)
c4_vectors = np.asarray(embeddings[c4_indices], dtype=np.float32)

c3_labels = c3["subcluster"].to_numpy()
c4_labels = c4["subcluster"].to_numpy()

c3_ids = sorted(np.unique(c3_labels))
c4_ids = sorted(np.unique(c4_labels))

# --------------------------------------------------
# CROSS-CLUSTER SIMILARITY ANALYSIS
# --------------------------------------------------

print("\nCalculating cross-cluster similarities...")
print("This compares every C3 article with every C4 article.")

pair_sums = {
    (a, b): 0.0
    for a in c3_ids
    for b in c4_ids
}

pair_counts = {
    (a, b): 0
    for a in c3_ids
    for b in c4_ids
}

# Best C4 match for every C3 article
c3_best_scores = np.full(len(c3), -np.inf, dtype=np.float32)
c3_best_indices = np.full(len(c3), -1, dtype=int)

# Best C3 match for every C4 article
c4_best_scores = np.full(len(c4), -np.inf, dtype=np.float32)
c4_best_indices = np.full(len(c4), -1, dtype=int)

for start in range(0, len(c3), BATCH_SIZE):

    end = min(start + BATCH_SIZE, len(c3))

    batch_vectors = c3_vectors[start:end]

    # Embeddings are normalized, so dot product = cosine similarity.
    similarities = batch_vectors @ c4_vectors.T

    # Aggregate exact mean similarities for each subcluster pair.
    batch_labels = c3_labels[start:end]

    for a in c3_ids:
        row_mask = batch_labels == a

        for b in c4_ids:
            col_mask = c4_labels == b

            values = similarities[np.ix_(row_mask, col_mask)]

            pair_sums[(a, b)] += values.sum(dtype=np.float64)
            pair_counts[(a, b)] += values.size

    # Best C4 match for each C3 article.
    local_best = similarities.argmax(axis=1)
    local_scores = similarities[
        np.arange(len(local_best)),
        local_best
    ]

    c3_best_scores[start:end] = local_scores
    c3_best_indices[start:end] = local_best

    # Best C3 match for each C4 article.
    batch_best = similarities.max(axis=0)
    batch_best_indices = similarities.argmax(axis=0)

    update_mask = batch_best > c4_best_scores

    c4_best_scores[update_mask] = batch_best[update_mask]
    c4_best_indices[update_mask] = (
        start + batch_best_indices[update_mask]
    )

    if (start // BATCH_SIZE) % 10 == 0:
        print(f"Processed {end:,} of {len(c3):,} C3 articles")

print("\nSimilarity calculations complete.")

# --------------------------------------------------
# EXPORT 3 x 3 SUBCLUSTER COMPARISON
# --------------------------------------------------

summary_rows = []

for (a, b), total in pair_sums.items():

    count = pair_counts[(a, b)]

    summary_rows.append({
        "c3_subcluster": a,
        "c4_subcluster": b,
        "article_pair_count": count,
        "mean_cosine_similarity": total / count
    })

summary = pd.DataFrame(summary_rows)

summary = summary.sort_values(
    "mean_cosine_similarity",
    ascending=False
)

summary.to_csv(
    OUTPUT_DIR / "c3_c4_subcluster_similarity.csv",
    index=False
)

print("\nSUBCLUSTER SIMILARITY RANKING")
print(summary.to_string(index=False))

# --------------------------------------------------
# EXPORT BEST MATCH FOR EACH C3 ARTICLE
# --------------------------------------------------

c3_matches = pd.DataFrame({
    "c3_link": c3["link"],
    "c3_title": c3["title_original"],
    "c3_subcluster": c3_labels,
    "c3_date": c3["date"],
    "c4_link": c4.iloc[c3_best_indices]["link"].to_numpy(),
    "c4_title": c4.iloc[c3_best_indices]["title_original"].to_numpy(),
    "c4_subcluster": c4_labels[c3_best_indices],
    "c4_date": c4.iloc[c3_best_indices]["date"].to_numpy(),
    "cosine_similarity": c3_best_scores
})

c3_matches.to_csv(
    OUTPUT_DIR / "c3_article_nearest_c4_match.csv",
    index=False
)

# --------------------------------------------------
# EXPORT BEST MATCH FOR EACH C4 ARTICLE
# --------------------------------------------------

c4_matches = pd.DataFrame({
    "c4_link": c4["link"],
    "c4_title": c4["title_original"],
    "c4_subcluster": c4_labels,
    "c4_date": c4["date"],
    "c3_link": c3.iloc[c4_best_indices]["link"].to_numpy(),
    "c3_title": c3.iloc[c4_best_indices]["title_original"].to_numpy(),
    "c3_subcluster": c3_labels[c4_best_indices],
    "c3_date": c3.iloc[c4_best_indices]["date"].to_numpy(),
    "cosine_similarity": c4_best_scores
})

c4_matches.to_csv(
    OUTPUT_DIR / "c4_article_nearest_c3_match.csv",
    index=False
)

# --------------------------------------------------
# EXPORT TOP 100 MATCHES
# --------------------------------------------------

top_matches = c3_matches.nlargest(
    TOP_MATCHES,
    "cosine_similarity"
)

top_matches.to_csv(
    OUTPUT_DIR / "top_100_cross_cluster_article_matches.csv",
    index=False
)

# --------------------------------------------------
# SUMMARY BY SUBCLUSTER
# --------------------------------------------------

nearest_summary = (
    c3_matches
    .groupby("c3_subcluster")["cosine_similarity"]
    .agg(["count", "mean", "median", "std", "min", "max"])
    .reset_index()
)

nearest_summary.to_csv(
    OUTPUT_DIR / "nearest_match_summary_by_c3_subcluster.csv",
    index=False
)

print("\nBEST MATCH SUMMARY BY C3 SUBCLUSTER")
print(nearest_summary.to_string(index=False))

# --------------------------------------------------
# FINAL OUTPUT
# --------------------------------------------------

print("\n" + "=" * 65)
print("C3 vs C4 COMPARISON COMPLETE")
print("=" * 65)

print("\nFiles saved to:")
print(OUTPUT_DIR)

print("\nGenerated files:")
for file in sorted(OUTPUT_DIR.glob("*.csv")):
    print("-", file.name)

print("\nTop 10 cross-cluster article matches:")
print(
    top_matches[
        [
            "c3_subcluster",
            "c3_title",
            "c4_subcluster",
            "c4_title",
            "cosine_similarity"
        ]
    ].head(10).to_string(index=False)
)
