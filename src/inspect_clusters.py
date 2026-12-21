import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

project_root = Path(__file__).resolve().parent.parent
data_folder = project_root / "data" / "processed"

# Load embeddings and matching article metadata
embeddings = np.load(data_folder / "clean_embeddings.npy")
df = pd.read_csv(data_folder / "clean_embedding_sample.csv")

# Create nine clusters
k = 9

model = KMeans(
    n_clusters=k,
    random_state=42,
    n_init=10
)

df["cluster"] = model.fit_predict(embeddings)

# Calculate each article's similarity to its cluster center
centers = model.cluster_centers_
similarities = cosine_similarity(embeddings, centers)

# Save all cluster assignments
output_path = data_folder / "clustered_articles.csv"
df.to_csv(output_path, index=False)

print("\n========== CLUSTER INSPECTION ==========")

for cluster_id in range(k):

    cluster_articles = df[df["cluster"] == cluster_id]

    print(f"\n{'=' * 60}")
    print(f"CLUSTER {cluster_id}")
    print(f"Article count: {len(cluster_articles)}")

    # Show the most common dataset categories
    print("\nMost common categories:")
    print(cluster_articles["category"].value_counts().head(3))

    # Find the five articles closest to the cluster center
    article_indices = np.where(
        df["cluster"].values == cluster_id
    )[0]

    ranked_indices = article_indices[
        np.argsort(similarities[article_indices, cluster_id])[::-1]
    ]

    print("\nMost representative articles:")

    for index in ranked_indices[:5]:
        row = df.iloc[index]

        print(f"\nTitle: {row['title_original']}")
        print(f"Date: {row['date']}")
        print(f"Similarity to center: "
              f"{similarities[index, cluster_id]:.4f}")

print("\nAll cluster assignments saved to:", output_path)
