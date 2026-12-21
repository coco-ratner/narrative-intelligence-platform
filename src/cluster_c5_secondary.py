
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

BASE_DIR = Path("data/processed")

INSPECTION_DIR = (
    BASE_DIR / "full_corpus_inspection"
)

OUTPUT_DIR = (
    INSPECTION_DIR / "c5_secondary_clustering"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLUSTER_FILE = (
    INSPECTION_DIR.parent / "full_corpus_clustered_articles.csv"
)

METADATA_FILE = (
    BASE_DIR / "full_corpus_embedding_metadata.csv"
)

EMBEDDINGS_FILE = (
    BASE_DIR / "full_corpus_embeddings.npy"
)

PRIMARY_CLUSTER = 5

K_VALUES = [3, 4, 5, 6, 7]

RANDOM_STATE = 42
BATCH_SIZE = 2048
MAX_ITER = 100
N_INIT = 3
EVALUATION_SAMPLE = 3000


# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------

print("Loading primary cluster assignments...")

clustered = pd.read_csv(CLUSTER_FILE)

c5_articles = clustered[
    clustered["cluster"] == PRIMARY_CLUSTER
].copy()

print(f"C5 articles: {len(c5_articles):,}")

if len(c5_articles) == 0:
    raise ValueError("No articles found in primary cluster C5.")


print("\nLoading embedding metadata...")

metadata = pd.read_csv(METADATA_FILE)

if metadata["link"].duplicated().any():
    raise ValueError("Duplicate links found in embedding metadata.")

# Map C5 article links to their original embedding row positions.
embedding_positions = pd.Series(
    np.arange(len(metadata)),
    index=metadata["link"]
)

c5_positions = c5_articles["link"].map(
    embedding_positions
)

if c5_positions.isna().any():
    missing = int(c5_positions.isna().sum())
    raise ValueError(
        f"{missing} C5 articles could not be matched to embeddings."
    )

c5_positions = c5_positions.to_numpy(dtype=int)


# ---------------------------------------------------------
# LOAD EMBEDDINGS
# ---------------------------------------------------------

print("\nLoading full-corpus embeddings...")

embeddings = np.load(
    EMBEDDINGS_FILE,
    mmap_mode="r"
)

if len(metadata) != embeddings.shape[0]:
    raise ValueError(
        "Embedding metadata and embedding array have different lengths."
    )

c5_embeddings = np.asarray(
    embeddings[c5_positions],
    dtype=np.float32
)

print("C5 embedding shape:", c5_embeddings.shape)


# ---------------------------------------------------------
# CREATE FIXED EVALUATION SAMPLE
# ---------------------------------------------------------

print("\nCreating fixed evaluation sample...")

rng = np.random.default_rng(RANDOM_STATE)

sample_size = min(
    EVALUATION_SAMPLE,
    len(c5_embeddings)
)

sample_indices = rng.choice(
    len(c5_embeddings),
    size=sample_size,
    replace=False
)

evaluation_embeddings = c5_embeddings[sample_indices]

print(f"Evaluation sample: {sample_size:,}")


# ---------------------------------------------------------
# TEST DIFFERENT NUMBERS OF SUBCLUSTERS
# ---------------------------------------------------------

experiment_results = []

best_silhouette = -1
best_model = None
best_labels = None
best_k = None

for k in K_VALUES:

    print("\n" + "=" * 65)
    print(f"TESTING C5 WITH K={k}")
    print("=" * 65)

    model = MiniBatchKMeans(
        n_clusters=k,
        batch_size=BATCH_SIZE,
        max_iter=MAX_ITER,
        n_init=N_INIT,
        random_state=RANDOM_STATE
    )

    model.fit(c5_embeddings)

    labels = model.labels_

    # Predict labels for the fixed evaluation sample.
    sample_labels = labels[sample_indices]

    score = silhouette_score(
        evaluation_embeddings,
        sample_labels,
        metric="cosine"
    )

    cluster_sizes = pd.Series(labels).value_counts()

    smallest = int(cluster_sizes.min())
    largest = int(cluster_sizes.max())

    print(f"Silhouette score: {score:.4f}")
    print(f"Smallest subcluster: {smallest:,}")
    print(f"Largest subcluster: {largest:,}")

    experiment_results.append({
        "k": k,
        "silhouette_score": score,
        "smallest_subcluster": smallest,
        "largest_subcluster": largest,
        "n_articles": len(labels)
    })

    if score > best_silhouette:

        best_silhouette = score
        best_model = model
        best_labels = labels.copy()
        best_k = k


# ---------------------------------------------------------
# SAVE EXPERIMENT RESULTS
# ---------------------------------------------------------

experiments = pd.DataFrame(experiment_results)

experiments.to_csv(
    OUTPUT_DIR / "c5_subcluster_experiments.csv",
    index=False
)


# ---------------------------------------------------------
# SAVE BEST MODEL
# ---------------------------------------------------------

print("\n" + "=" * 65)
print("BEST C5 SECONDARY-CLUSTERING MODEL")
print("=" * 65)

print(f"Selected K: {best_k}")
print(f"Silhouette score: {best_silhouette:.4f}")

joblib.dump(
    best_model,
    OUTPUT_DIR / "c5_subcluster_best_model.joblib"
)


# ---------------------------------------------------------
# SAVE ARTICLE ASSIGNMENTS
# ---------------------------------------------------------

c5_articles = c5_articles.reset_index(drop=True)

c5_articles["subcluster"] = best_labels

assignment_file = (
    OUTPUT_DIR / "c5_subclustered_articles.csv"
)

c5_articles.to_csv(
    assignment_file,
    index=False
)


# ---------------------------------------------------------
# SUBCLUSTER SUMMARY
# ---------------------------------------------------------

summary = (
    c5_articles.groupby("subcluster")
    .agg(
        article_count=("link", "count"),
        earliest_date=("date", "min"),
        latest_date=("date", "max")
    )
    .reset_index()
)

summary["percentage"] = (
    summary["article_count"] / len(c5_articles) * 100
)

summary.to_csv(
    OUTPUT_DIR / "c5_subcluster_summary.csv",
    index=False
)


# ---------------------------------------------------------
# DISPLAY RESULTS
# ---------------------------------------------------------

print("\nSUBCLUSTER SIZES")

print(
    summary[
        [
            "subcluster",
            "article_count",
            "percentage",
            "earliest_date",
            "latest_date"
        ]
    ].round(2).to_string(index=False)
)


print("\nALL EXPERIMENTS")

print(
    experiments.round(4).to_string(index=False)
)


print("\n" + "=" * 65)
print("FILES SAVED")
print("=" * 65)

print(OUTPUT_DIR / "c5_subcluster_experiments.csv")
print(OUTPUT_DIR / "c5_subcluster_best_model.joblib")
print(OUTPUT_DIR / "c5_subclustered_articles.csv")
print(OUTPUT_DIR / "c5_subcluster_summary.csv")

print("\nIMPORTANT:")
print(
    "Silhouette scores use cosine distance, while MiniBatchKMeans "
    "optimizes Euclidean distances."
)
print(
    "The selected K is a provisional model choice, not proof that "
    "the cluster contains exactly this number of narratives."
)
