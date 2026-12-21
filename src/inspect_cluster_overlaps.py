
import os
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------------------------
# 1. FILE LOCATIONS
# --------------------------------------------------

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CLUSTER_FILE = os.path.join(
    PROJECT_DIR, "data", "processed", "clustered_articles.csv"
)

EMBEDDING_FILE = os.path.join(
    PROJECT_DIR, "data", "processed", "clean_embedding_sample.csv"
)

VECTOR_FILE = os.path.join(
    PROJECT_DIR, "data", "processed", "clean_embeddings.npy"
)

OUTPUT_DIR = os.path.join(PROJECT_DIR, "data", "processed")


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\nLoading article and embedding data...")

clusters = pd.read_csv(CLUSTER_FILE)
sample = pd.read_csv(EMBEDDING_FILE)
embeddings = np.load(VECTOR_FILE)

# Match each embedding to its article and cluster.
lookup = clusters.set_index("link")["cluster"]
sample["cluster"] = sample["link"].map(lookup)

if sample["cluster"].isna().any():
    raise ValueError("Some articles could not be matched to clusters.")

if len(sample) != len(embeddings):
    raise ValueError("Embedding and article counts do not match.")

# Normalize vectors.
norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
embeddings = embeddings / np.maximum(norms, 1e-12)

print("Articles loaded:", len(sample))


# --------------------------------------------------
# 3. SELECT CLUSTER PAIRS
# --------------------------------------------------

cluster_pairs = [
    (1, 6),
    (5, 6),
    (0, 6),
    (2, 5)
]

all_results = []
summary_results = []


# --------------------------------------------------
# 4. COMPARE ARTICLES ACROSS CLUSTERS
# --------------------------------------------------

for cluster_a, cluster_b in cluster_pairs:

    print(f"\n{'=' * 60}")
    print(f"CLUSTER {cluster_a} VS CLUSTER {cluster_b}")
    print("=" * 60)

    indices_a = np.where(
        sample["cluster"].to_numpy() == cluster_a
    )[0]

    indices_b = np.where(
        sample["cluster"].to_numpy() == cluster_b
    )[0]

    vectors_a = embeddings[indices_a]
    vectors_b = embeddings[indices_b]

    similarity = cosine_similarity(vectors_a, vectors_b)

    # Summary statistics across every cross-cluster pair.
    summary_results.append({
        "cluster_1": cluster_a,
        "cluster_2": cluster_b,
        "articles_1": len(indices_a),
        "articles_2": len(indices_b),
        "pair_count": similarity.size,
        "mean_similarity": similarity.mean(),
        "median_similarity": np.median(similarity),
        "90th_percentile": np.percentile(similarity, 90)
    })

    # Find the 10 most similar individual article pairs.
    flat_indices = np.argsort(similarity.ravel())[::-1][:10]

    for rank, flat_index in enumerate(flat_indices, start=1):

        i, j = np.unravel_index(flat_index, similarity.shape)

        article_a = sample.iloc[indices_a[i]]
        article_b = sample.iloc[indices_b[j]]

        result = {
            "cluster_1": cluster_a,
            "cluster_2": cluster_b,
            "rank": rank,
            "similarity": similarity[i, j],
            "title_1": article_a["title_original"],
            "title_2": article_b["title_original"],
            "date_1": article_a["date"],
            "date_2": article_b["date"],
            "link_1": article_a["link"],
            "link_2": article_b["link"]
        }

        all_results.append(result)

        if rank <= 5:
            print(f"\nRank {rank} | Similarity: {similarity[i, j]:.4f}")
            print("Article A:", article_a["title_original"])
            print("Article B:", article_b["title_original"])


# --------------------------------------------------
# 5. SAVE RESULTS
# --------------------------------------------------

summary_df = pd.DataFrame(summary_results)
pairs_df = pd.DataFrame(all_results)

summary_path = os.path.join(
    OUTPUT_DIR, "cluster_overlap_summary.csv"
)

pairs_path = os.path.join(
    OUTPUT_DIR, "cluster_overlap_articles.csv"
)

summary_df.to_csv(summary_path, index=False)
pairs_df.to_csv(pairs_path, index=False)

print("\n========== OVERLAP SUMMARY ==========")

print(
    summary_df.to_string(
        index=False,
        formatters={
            "mean_similarity": "{:.4f}".format,
            "median_similarity": "{:.4f}".format,
            "90th_percentile": "{:.4f}".format
        }
    )
)

print("\nFiles saved:")
print(summary_path)
print(pairs_path)

print("\nCluster overlap analysis complete.")
