
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score


# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = (
    DATA_DIR
    / "full_corpus_inspection"
    / "c4_secondary_clustering"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
BATCH_SIZE = 1024
MAX_ITER = 100
N_INIT = 5
EVALUATION_SAMPLE = 3000

K_VALUES = [3, 4, 5, 6, 7]


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("Loading C4 data...")

metadata = pd.read_csv(
    DATA_DIR / "full_corpus_embedding_metadata.csv"
)

primary = pd.read_csv(
    DATA_DIR / "full_corpus_clustered_articles.csv"
)

embeddings = np.load(
    DATA_DIR / "full_corpus_embeddings.npy",
    mmap_mode="r"
)

if len(metadata) != len(primary):
    raise ValueError("Metadata and clustering row counts differ.")

if len(metadata) != embeddings.shape[0]:
    raise ValueError("Metadata and embedding row counts differ.")

if not metadata["link"].equals(primary["link"]):
    raise ValueError("Metadata and cluster assignments are misaligned.")

# Select C4 articles
c4_mask = primary["cluster"] == 4

c4_metadata = metadata.loc[c4_mask].copy().reset_index(drop=True)

c4_indices = np.flatnonzero(c4_mask.to_numpy())

c4_embeddings = np.asarray(
    embeddings[c4_indices],
    dtype=np.float32
)

print(f"C4 articles: {len(c4_metadata):,}")
print(f"Embedding dimensions: {c4_embeddings.shape}")


# --------------------------------------------------
# 3. TEST SECONDARY CLUSTER COUNTS
# --------------------------------------------------

print("\nTesting secondary cluster counts...")

rng = np.random.default_rng(RANDOM_STATE)

sample_size = min(
    EVALUATION_SAMPLE,
    len(c4_metadata)
)

sample_indices = rng.choice(
    len(c4_metadata),
    size=sample_size,
    replace=False
)

evaluation_embeddings = c4_embeddings[sample_indices]

results = []

best_score = -1
best_model = None
best_k = None
best_labels = None

for k in K_VALUES:

    print(f"\nTesting K={k}...")

    model = MiniBatchKMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        batch_size=BATCH_SIZE,
        max_iter=MAX_ITER,
        n_init=N_INIT
    )

    model.fit(c4_embeddings)

    labels = model.labels_

    evaluation_labels = model.predict(
        evaluation_embeddings
    )

    score = silhouette_score(
        evaluation_embeddings,
        evaluation_labels,
        metric="cosine"
    )

    cluster_sizes = pd.Series(labels).value_counts()

    result = {
        "k": k,
        "silhouette_score": score,
        "smallest_cluster": cluster_sizes.min(),
        "largest_cluster": cluster_sizes.max(),
        "cluster_sizes": cluster_sizes.sort_index().to_dict()
    }

    results.append(result)

    print(
        f"K={k} | "
        f"Silhouette={score:.5f} | "
        f"Smallest={cluster_sizes.min()} | "
        f"Largest={cluster_sizes.max()}"
    )

    if score > best_score:
        best_score = score
        best_model = model
        best_k = k
        best_labels = labels.copy()


# --------------------------------------------------
# 4. SAVE EXPERIMENT RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "c4_subcluster_experiments.csv",
    index=False
)


# --------------------------------------------------
# 5. SAVE BEST SECONDARY MODEL
# --------------------------------------------------

import joblib

joblib.dump(
    best_model,
    OUTPUT_DIR / "c4_subcluster_best_model.joblib"
)


# --------------------------------------------------
# 6. SAVE ARTICLE ASSIGNMENTS
# --------------------------------------------------

c4_metadata["subcluster"] = best_labels

c4_metadata.to_csv(
    OUTPUT_DIR / "c4_subclustered_articles.csv",
    index=False
)


# --------------------------------------------------
# 7. CREATE SUBCLUSTER SUMMARY
# --------------------------------------------------

summary = (
    c4_metadata
    .groupby("subcluster")
    .agg(
        article_count=("link", "count"),
        start_date=("date", "min"),
        end_date=("date", "max")
    )
    .reset_index()
)

summary["percentage"] = (
    summary["article_count"]
    / len(c4_metadata)
    * 100
)

summary.to_csv(
    OUTPUT_DIR / "c4_subcluster_summary.csv",
    index=False
)


# --------------------------------------------------
# 8. FINAL OUTPUT
# --------------------------------------------------

print("\n" + "=" * 60)
print("C4 SECONDARY CLUSTERING COMPLETE")
print("=" * 60)

print(f"\nSelected K: {best_k}")
print(f"Best silhouette: {best_score:.5f}")

print("\nSubcluster sizes:")

print(summary.to_string(index=False))

print(f"\nFiles saved to:\n{OUTPUT_DIR}")
