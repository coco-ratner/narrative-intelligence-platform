
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\nLoading cluster and embedding data...")

clusters = pd.read_csv(CLUSTER_FILE)
embedding_sample = pd.read_csv(EMBEDDING_FILE)
embeddings = np.load(VECTOR_FILE)

print("Articles in cluster file:", len(clusters))
print("Articles in embedding file:", len(embedding_sample))
print("Embedding dimensions:", embeddings.shape)


# --------------------------------------------------
# 3. MATCH ARTICLES TO THEIR CLUSTERS
# --------------------------------------------------

cluster_lookup = clusters.set_index("link")["cluster"]

cluster_labels = embedding_sample["link"].map(cluster_lookup)

if cluster_labels.isna().any():
    raise ValueError("Some embedding articles could not be matched to clusters.")

if len(embedding_sample) != len(embeddings):
    raise ValueError("Embedding rows do not match the embedding sample.")

cluster_labels = cluster_labels.to_numpy()

# Normalize each article embedding.
norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
normalized_embeddings = embeddings / np.maximum(norms, 1e-12)


# --------------------------------------------------
# 4. CALCULATE CLUSTER CENTROIDS
# --------------------------------------------------

unique_clusters = sorted(np.unique(cluster_labels))

centroids = []
cluster_sizes = []

for cluster_id in unique_clusters:

    cluster_vectors = normalized_embeddings[
        cluster_labels == cluster_id
    ]

    centroid = cluster_vectors.mean(axis=0)

    # Normalize the centroid.
    centroid = centroid / max(np.linalg.norm(centroid), 1e-12)

    centroids.append(centroid)
    cluster_sizes.append(len(cluster_vectors))

centroids = np.array(centroids)


# --------------------------------------------------
# 5. CALCULATE COSINE SIMILARITY BETWEEN CENTROIDS
# --------------------------------------------------

similarity_matrix = centroids @ centroids.T

similarity_df = pd.DataFrame(
    similarity_matrix,
    index=[f"Cluster {c}" for c in unique_clusters],
    columns=[f"Cluster {c}" for c in unique_clusters]
)

matrix_path = os.path.join(
    OUTPUT_DIR, "cluster_centroid_similarity.csv"
)

similarity_df.to_csv(matrix_path)


# --------------------------------------------------
# 6. IDENTIFY THE MOST SIMILAR CLUSTER PAIRS
# --------------------------------------------------

pairs = []

for i in range(len(unique_clusters)):
    for j in range(i + 1, len(unique_clusters)):

        pairs.append({
            "cluster_1": unique_clusters[i],
            "cluster_2": unique_clusters[j],
            "cosine_similarity": similarity_matrix[i, j],
            "cluster_1_size": cluster_sizes[i],
            "cluster_2_size": cluster_sizes[j]
        })

pairs_df = pd.DataFrame(pairs)

pairs_df = pairs_df.sort_values(
    by="cosine_similarity",
    ascending=False
)

pairs_path = os.path.join(
    OUTPUT_DIR, "cluster_similarity_pairs.csv"
)

pairs_df.to_csv(pairs_path, index=False)


# --------------------------------------------------
# 7. CREATE A HEATMAP
# --------------------------------------------------

labels = [
    f"C{cluster_id}\n(n={size})"
    for cluster_id, size in zip(unique_clusters, cluster_sizes)
]

fig, ax = plt.subplots(figsize=(11, 9))

image = ax.imshow(
    similarity_matrix,
    cmap="YlOrRd",
    vmin=0,
    vmax=1
)

ax.set_xticks(range(len(labels)))
ax.set_yticks(range(len(labels)))

ax.set_xticklabels(labels)
ax.set_yticklabels(labels)

ax.set_title(
    "Cosine Similarity Between Cluster Centroids",
    fontsize=14,
    pad=18
)

for i in range(len(unique_clusters)):
    for j in range(len(unique_clusters)):

        ax.text(
            j,
            i,
            f"{similarity_matrix[i, j]:.2f}",
            ha="center",
            va="center",
            fontsize=9
        )

plt.colorbar(image, ax=ax, label="Cosine similarity")
plt.tight_layout()

heatmap_path = os.path.join(
    OUTPUT_DIR, "cluster_similarity_heatmap.png"
)

plt.savefig(heatmap_path, dpi=300)
plt.close()


# --------------------------------------------------
# 8. DISPLAY RESULTS
# --------------------------------------------------

print("\n========== CLUSTER SIMILARITY RESULTS ==========")

print("\nMost similar cluster pairs:\n")

print(
    pairs_df.head(15).to_string(
        index=False,
        formatters={"cosine_similarity": "{:.4f}".format}
    )
)

print("\n========== OUTPUT FILES ==========")

print("Similarity matrix:", matrix_path)
print("Cluster pairs:", pairs_path)
print("Heatmap:", heatmap_path)

print("\nAnalysis complete.")
