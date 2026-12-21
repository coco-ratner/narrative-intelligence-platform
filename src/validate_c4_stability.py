import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score


# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"

C4_DIR = (
    DATA_DIR
    / "full_corpus_inspection"
    / "c4_secondary_clustering"
)

OUTPUT_DIR = C4_DIR / "stability_validation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [21, 42, 84, 123, 2026]

N_CLUSTERS = 3
BATCH_SIZE = 1024
MAX_ITER = 100
N_INIT = 5


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("Loading C4 assignments, metadata, and embeddings...")

c4_articles = pd.read_csv(
    C4_DIR / "c4_subclustered_articles.csv"
)

metadata = pd.read_csv(
    DATA_DIR / "full_corpus_embedding_metadata.csv"
)

embeddings = np.load(
    DATA_DIR / "full_corpus_embeddings.npy",
    mmap_mode="r"
)

print(f"C4 articles: {len(c4_articles):,}")
print(f"Embedding matrix: {embeddings.shape}")


# --------------------------------------------------
# 3. VERIFY DATA ALIGNMENT
# --------------------------------------------------

if not metadata["link"].is_unique:
    raise ValueError("Duplicate links found in embedding metadata.")

if not c4_articles["link"].is_unique:
    raise ValueError("Duplicate links found in C4 assignments.")

if "subcluster" not in c4_articles.columns:
    raise ValueError(
        "Expected a 'subcluster' column in C4 assignments."
    )

if len(metadata) != embeddings.shape[0]:
    raise ValueError(
        "Metadata rows do not match embedding matrix rows."
    )

if c4_articles["subcluster"].nunique() != N_CLUSTERS:
    raise ValueError(
        "The original C4 assignments do not contain exactly 3 subclusters."
    )

# Map each article link to its original embedding row.
link_to_index = pd.Series(
    np.arange(len(metadata)),
    index=metadata["link"]
)

row_indices = c4_articles["link"].map(link_to_index)

if row_indices.isna().any():
    raise ValueError(
        "Some C4 articles could not be matched to embeddings."
    )

row_indices = row_indices.astype(int).to_numpy()

X = np.asarray(embeddings[row_indices], dtype=np.float32)

original_labels = c4_articles["subcluster"].to_numpy()

print("\nData alignment verified.")
print(f"C4 embedding matrix: {X.shape}")

print("\nOriginal subcluster sizes:")
print(
    pd.Series(original_labels)
    .value_counts()
    .sort_index()
)


# --------------------------------------------------
# 4. RUN CLUSTERING WITH MULTIPLE SEEDS
# --------------------------------------------------

print("\n" + "=" * 70)
print("C4 STABILITY VALIDATION")
print("=" * 70)

all_assignments = {}

seed_results = []

for seed in SEEDS:

    print(f"\nRunning MiniBatchKMeans with seed {seed}...")

    model = MiniBatchKMeans(
        n_clusters=N_CLUSTERS,
        random_state=seed,
        batch_size=BATCH_SIZE,
        max_iter=MAX_ITER,
        n_init=N_INIT
    )

    labels = model.fit_predict(X)

    all_assignments[seed] = labels

    ari = adjusted_rand_score(
        original_labels,
        labels
    )

    cluster_sizes = (
        pd.Series(labels)
        .value_counts()
        .sort_index()
        .tolist()
    )

    seed_results.append({
        "seed": seed,
        "ari_vs_original": ari,
        "cluster_sizes": str(cluster_sizes)
    })

    print(f"ARI vs original: {ari:.4f}")
    print(f"Cluster sizes: {cluster_sizes}")


# --------------------------------------------------
# 5. SAVE SEED RESULTS
# --------------------------------------------------

seed_results_df = pd.DataFrame(seed_results)

seed_results_df.to_csv(
    OUTPUT_DIR / "c4_stability_seed_results.csv",
    index=False
)


# --------------------------------------------------
# 6. PAIRWISE ARI COMPARISON
# --------------------------------------------------

print("\nCalculating pairwise ARI scores...")

pairwise_results = []

for i, seed_a in enumerate(SEEDS):

    for seed_b in SEEDS[i + 1:]:

        ari = adjusted_rand_score(
            all_assignments[seed_a],
            all_assignments[seed_b]
        )

        pairwise_results.append({
            "seed_a": seed_a,
            "seed_b": seed_b,
            "ari": ari
        })

pairwise_df = pd.DataFrame(pairwise_results)

pairwise_df.to_csv(
    OUTPUT_DIR / "c4_stability_pairwise_ari.csv",
    index=False
)


# --------------------------------------------------
# 7. SAVE ARTICLE-LEVEL ASSIGNMENTS
# --------------------------------------------------

print("\nSaving article-level assignments...")

assignment_df = c4_articles[
    ["link", "subcluster"]
].copy()

assignment_df = assignment_df.rename(
    columns={"subcluster": "original_subcluster"}
)

for seed in SEEDS:

    assignment_df[f"seed_{seed}"] = all_assignments[seed]

assignment_df.to_csv(
    OUTPUT_DIR / "c4_stability_article_assignments.csv",
    index=False
)


# --------------------------------------------------
# 8. SUMMARY
# --------------------------------------------------

print("\n" + "=" * 70)
print("C4 STABILITY RESULTS")
print("=" * 70)

print("\nARI against original assignments:")
print(seed_results_df.to_string(index=False))

print("\nPairwise ARI:")
print(pairwise_df.to_string(index=False))

print("\nOverall statistics:")

print(
    f"Mean ARI vs original: "
    f"{seed_results_df['ari_vs_original'].mean():.4f}"
)

print(
    f"Minimum ARI vs original: "
    f"{seed_results_df['ari_vs_original'].min():.4f}"
)

print(
    f"Maximum ARI vs original: "
    f"{seed_results_df['ari_vs_original'].max():.4f}"
)

print(
    f"Mean pairwise ARI: "
    f"{pairwise_df['ari'].mean():.4f}"
)


# --------------------------------------------------
# 9. FINAL OUTPUT
# --------------------------------------------------

print("\n" + "=" * 70)
print("C4 STABILITY VALIDATION COMPLETE")
print("=" * 70)

print("\nFiles saved to:")
print(OUTPUT_DIR)