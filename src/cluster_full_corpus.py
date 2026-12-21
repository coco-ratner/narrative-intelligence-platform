
import os
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_DIR = os.path.join(
    PROJECT_DIR, "data", "processed"
)

EMBEDDING_FILE = os.path.join(
    DATA_DIR, "full_corpus_embeddings.npy"
)

METADATA_FILE = os.path.join(
    DATA_DIR, "full_corpus_embedding_metadata.csv"
)

RESULTS_FILE = os.path.join(
    DATA_DIR, "full_corpus_clustering_experiments.csv"
)

CLUSTERED_FILE = os.path.join(
    DATA_DIR, "full_corpus_clustered_articles.csv"
)

SUMMARY_FILE = os.path.join(
    DATA_DIR, "full_corpus_cluster_summary.csv"
)

MODEL_FILE = os.path.join(
    DATA_DIR, "full_corpus_best_model.joblib"
)

CLUSTER_COUNTS = [8, 9, 10, 12, 15]

BATCH_SIZE = 2048
MAX_ITER = 100
N_INIT = 3
EVALUATION_SAMPLE_SIZE = 3000
RANDOM_STATE = 42


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\nLoading full-corpus embeddings...")

embeddings = np.load(
    EMBEDDING_FILE,
    mmap_mode="r"
)

metadata = pd.read_csv(METADATA_FILE)

print("Embedding shape:", embeddings.shape)
print("Metadata rows:", len(metadata))

if len(metadata) != embeddings.shape[0]:
    raise ValueError(
        "Metadata and embedding row counts do not match."
    )

if embeddings.shape[1] != 384:
    raise ValueError("Unexpected embedding dimensions.")

if not np.isfinite(embeddings).all():
    raise ValueError("Embeddings contain invalid numerical values.")


# --------------------------------------------------
# 3. PREPARE EVALUATION SAMPLE
# --------------------------------------------------

print("\nPreparing evaluation sample...")

rng = np.random.default_rng(RANDOM_STATE)

evaluation_indices = rng.choice(
    len(metadata),
    size=min(EVALUATION_SAMPLE_SIZE, len(metadata)),
    replace=False
)

evaluation_embeddings = np.asarray(
    embeddings[evaluation_indices],
    dtype=np.float32
)

print(
    "Articles used for silhouette evaluation:",
    len(evaluation_indices)
)


# --------------------------------------------------
# 4. TEST DIFFERENT CLUSTER COUNTS
# --------------------------------------------------

experiment_results = []
best_score = -1
best_labels = None
best_model = None
best_k = None

for k in CLUSTER_COUNTS:

    print("\n" + "=" * 55)
    print(f"TRAINING MODEL: K = {k}")
    print("=" * 55)

    start_time = time.time()

    model = MiniBatchKMeans(
        n_clusters=k,
        batch_size=BATCH_SIZE,
        max_iter=MAX_ITER,
        n_init=N_INIT,
        random_state=RANDOM_STATE,
        reassignment_ratio=0.01
    )

    labels = model.fit_predict(embeddings)

    # Evaluate the model on the same fixed sample
    # for every candidate cluster count.
    sample_labels = labels[evaluation_indices]

    score = silhouette_score(
        evaluation_embeddings,
        sample_labels,
        metric="cosine"
    )

    counts = pd.Series(labels).value_counts()

    elapsed = time.time() - start_time

    result = {
        "k": k,
        "silhouette_score": score,
        "inertia": model.inertia_,
        "smallest_cluster": int(counts.min()),
        "largest_cluster": int(counts.max()),
        "training_seconds": elapsed
    }

    experiment_results.append(result)

    print(f"Silhouette score: {score:.4f}")
    print(f"Smallest cluster: {counts.min():,}")
    print(f"Largest cluster: {counts.max():,}")
    print(f"Training time: {elapsed / 60:.2f} minutes")

    if score > best_score:

        best_score = score
        best_labels = labels.copy()
        best_model = model
        best_k = k


# --------------------------------------------------
# 5. SAVE EXPERIMENT RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(experiment_results)

results_df = results_df.sort_values(
    "silhouette_score",
    ascending=False
)

results_df.to_csv(
    RESULTS_FILE,
    index=False
)


# --------------------------------------------------
# 6. SAVE BEST MODEL
# --------------------------------------------------

print("\nSaving best-performing model...")

joblib.dump(
    best_model,
    MODEL_FILE
)


# --------------------------------------------------
# 7. SAVE FULL ARTICLE CLUSTER ASSIGNMENTS
# --------------------------------------------------

clustered = metadata.copy()
clustered["cluster"] = best_labels

clustered.to_csv(
    CLUSTERED_FILE,
    index=False
)


# --------------------------------------------------
# 8. CREATE CLUSTER SUMMARY
# --------------------------------------------------

summary = (
    clustered.groupby("cluster")
    .agg(
        article_count=("link", "count"),
        earliest_date=("date", "min"),
        latest_date=("date", "max"),
        unique_categories=("category", "nunique")
    )
    .reset_index()
)

summary["percentage_of_corpus"] = (
    summary["article_count"] / len(clustered) * 100
)

summary = summary.sort_values(
    "article_count",
    ascending=False
)

summary.to_csv(
    SUMMARY_FILE,
    index=False
)


# --------------------------------------------------
# 9. DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 60)
print("FULL-CORPUS CLUSTERING RESULTS")
print("=" * 60)

print("\nExperiment comparison:")

print(
    results_df.to_string(
        index=False,
        formatters={
            "silhouette_score": "{:.4f}".format,
            "inertia": "{:.2f}".format,
            "training_seconds": "{:.1f}".format
        }
    )
)

print("\nSelected cluster count:", best_k)
print(f"Best silhouette score: {best_score:.4f}")

print("\n========== CLUSTER SUMMARY ==========")

print(
    summary.to_string(
        index=False,
        formatters={
            "percentage_of_corpus": "{:.2f}%".format
        }
    )
)

print("\n========== SAVED FILES ==========")

print(RESULTS_FILE)
print(CLUSTERED_FILE)
print(SUMMARY_FILE)
print(MODEL_FILE)

print("\nFull-corpus clustering complete.")