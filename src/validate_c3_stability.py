
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data" / "processed"

METADATA_FILE = DATA_DIR / "full_corpus_embedding_metadata.csv"
CLUSTER_FILE = DATA_DIR / "full_corpus_clustered_articles.csv"
EMBEDDING_FILE = DATA_DIR / "full_corpus_embeddings.npy"

C3_FILE = (
    DATA_DIR / "full_corpus_inspection"
    / "c3_secondary_clustering"
    / "c3_subclustered_articles.csv"
)

MODEL_FILE = (
    DATA_DIR / "full_corpus_inspection"
    / "c3_secondary_clustering"
    / "c3_subcluster_best_model.joblib"
)

OUTPUT_DIR = (
    DATA_DIR / "full_corpus_inspection"
    / "c3_secondary_clustering"
    / "stability_validation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

K = 3
SEEDS = [21, 42, 84, 123, 2026]

BATCH_SIZE = 1024
MAX_ITER = 100
N_INIT = 5


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading C3 data and embeddings...")

metadata = pd.read_csv(METADATA_FILE)
primary_clusters = pd.read_csv(CLUSTER_FILE)
c3_articles = pd.read_csv(C3_FILE)

embeddings = np.load(EMBEDDING_FILE, mmap_mode="r")

# Verify unique article identifiers.
for name, frame in [
    ("Metadata", metadata),
    ("Primary clusters", primary_clusters),
    ("C3 articles", c3_articles)
]:
    if frame["link"].duplicated().any():
        raise ValueError(f"Duplicate links found in {name}.")

if len(metadata) != embeddings.shape[0]:
    raise ValueError("Metadata and embedding row counts do not match.")

# Verify that the saved C3 articles belong to primary cluster C3.
primary_lookup = primary_clusters.set_index("link")["cluster"]
primary_labels = c3_articles["link"].map(primary_lookup)

if primary_labels.isna().any():
    raise ValueError("Some C3 articles have no primary cluster assignment.")

if not (primary_labels == 3).all():
    raise ValueError("The C3 file contains articles outside primary cluster C3.")

# Recover the original embedding row positions using article links.
embedding_index = pd.Series(
    np.arange(len(metadata)),
    index=metadata["link"]
)

indices = c3_articles["link"].map(embedding_index)

if indices.isna().any():
    raise ValueError("Some C3 articles cannot be matched to embeddings.")

indices = indices.to_numpy(dtype=int)

X = np.asarray(embeddings[indices], dtype=np.float32)

baseline_labels = c3_articles["subcluster"].to_numpy(dtype=int)

if len(X) != len(baseline_labels):
    raise ValueError("Embedding and baseline label counts do not match.")

if set(np.unique(baseline_labels)) != {0, 1, 2}:
    raise ValueError("Expected exactly three original subclusters.")

print(f"Articles loaded: {len(c3_articles):,}")
print(f"Embedding matrix: {X.shape}")
print("Article-to-embedding alignment verified.")


# ============================================================
# LOAD ORIGINAL MODEL
# ============================================================

print("\nLoading original K=3 model...")

original_model = joblib.load(MODEL_FILE)

if original_model.n_clusters != K:
    raise ValueError("Original model does not have three clusters.")

# Confirm that the stored model reproduces the original assignments.
model_predictions = original_model.predict(X)

baseline_model_ari = adjusted_rand_score(
    baseline_labels,
    model_predictions
)

print(
    "Original saved model vs stored article assignments ARI: "
    f"{baseline_model_ari:.4f}"
)


# ============================================================
# TRAIN MODELS WITH DIFFERENT RANDOM SEEDS
# ============================================================

results = []
all_assignments = pd.DataFrame({
    "link": c3_articles["link"],
    "baseline_subcluster": baseline_labels
})

models = {}

print("\nRunning stability experiments...")

for seed in SEEDS:

    print(f"\nTraining model with random seed {seed}...")

    model = MiniBatchKMeans(
        n_clusters=K,
        random_state=seed,
        batch_size=BATCH_SIZE,
        max_iter=MAX_ITER,
        n_init=N_INIT
    )

    model.fit(X)

    labels = model.labels_

    ari = adjusted_rand_score(
        baseline_labels,
        labels
    )

    counts = np.bincount(labels, minlength=K)

    results.append({
        "random_seed": seed,
        "ari_vs_baseline": ari,
        "subcluster_0_size": int(counts[0]),
        "subcluster_1_size": int(counts[1]),
        "subcluster_2_size": int(counts[2]),
        "smallest_cluster": int(counts.min()),
        "largest_cluster": int(counts.max())
    })

    all_assignments[f"seed_{seed}"] = labels

    models[seed] = model

    print(f"ARI vs original: {ari:.4f}")
    print(f"Cluster sizes: {counts.tolist()}")


# ============================================================
# PAIRWISE AGREEMENT BETWEEN ALL RUNS
# ============================================================

print("\nCalculating pairwise agreement...")

assignment_columns = [
    f"seed_{seed}" for seed in SEEDS
]

pairwise_rows = []

for i, seed_a in enumerate(SEEDS):

    for seed_b in SEEDS[i + 1:]:

        ari = adjusted_rand_score(
            all_assignments[f"seed_{seed_a}"],
            all_assignments[f"seed_{seed_b}"]
        )

        pairwise_rows.append({
            "seed_a": seed_a,
            "seed_b": seed_b,
            "adjusted_rand_index": ari
        })

pairwise_df = pd.DataFrame(pairwise_rows)


# ============================================================
# SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "c3_stability_seed_results.csv",
    index=False
)

pairwise_df.to_csv(
    OUTPUT_DIR / "c3_stability_pairwise_ari.csv",
    index=False
)

all_assignments.to_csv(
    OUTPUT_DIR / "c3_stability_article_assignments.csv",
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("C3 CLUSTER STABILITY VALIDATION")
print("=" * 65)

print("\nAGREEMENT WITH ORIGINAL MODEL")
print(results_df.to_string(index=False))

print("\nPAIRWISE AGREEMENT BETWEEN NEW RUNS")
print(pairwise_df.to_string(index=False))

print("\nSTABILITY SUMMARY")

print(
    "Mean ARI vs original: "
    f"{results_df['ari_vs_baseline'].mean():.4f}"
)

print(
    "Minimum ARI vs original: "
    f"{results_df['ari_vs_baseline'].min():.4f}"
)

print(
    "Maximum ARI vs original: "
    f"{results_df['ari_vs_baseline'].max():.4f}"
)

print(
    "Mean pairwise ARI: "
    f"{pairwise_df['adjusted_rand_index'].mean():.4f}"
)

print(
    "Minimum pairwise ARI: "
    f"{pairwise_df['adjusted_rand_index'].min():.4f}"
)

print(f"\nResults saved to:\n{OUTPUT_DIR}")