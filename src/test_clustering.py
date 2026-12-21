import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

project_root = Path(__file__).resolve().parent.parent
data_folder = project_root / "data" / "processed"

embeddings = np.load(data_folder / "clean_embeddings.npy")

results = []

print("\n========== CLUSTERING EXPERIMENT ==========")

for k in range(3, 16):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(embeddings)

    silhouette = silhouette_score(
        embeddings,
        labels,
        metric="cosine"
    )

    cluster_sizes = pd.Series(labels).value_counts()

    results.append({
        "clusters": k,
        "silhouette_score": silhouette,
        "smallest_cluster": cluster_sizes.min(),
        "largest_cluster": cluster_sizes.max()
    })

    print(
        f"K={k:2} | "
        f"Silhouette={silhouette:.4f} | "
        f"Smallest cluster={cluster_sizes.min()} | "
        f"Largest cluster={cluster_sizes.max()}"
    )

results_df = pd.DataFrame(results)

results_df.to_csv(
    data_folder / "clustering_experiment.csv",
    index=False
)

print("\nResults saved to clustering_experiment.csv")
