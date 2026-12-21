
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.optimize import linear_sum_assignment
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_DIR / "data" / "processed"

INSPECTION_DIR = (
    DATA_DIR / "full_corpus_inspection"
)

C5_DIR = (
    INSPECTION_DIR / "c5_secondary_clustering"
)

OUTPUT_DIR = C5_DIR / "transition_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EMBEDDINGS_FILE = DATA_DIR / "full_corpus_embeddings.npy"

METADATA_FILE = DATA_DIR / "full_corpus_embedding_metadata.csv"

C5_ASSIGNMENTS_FILE = C5_DIR / "c5_subclustered_articles.csv"

SEEDS = [21, 42, 84, 123, 2026]

N_CLUSTERS = 3
BATCH_SIZE = 2048
MAX_ITER = 100
N_INIT = 10


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading C5 assignments...")

c5 = pd.read_csv(C5_ASSIGNMENTS_FILE)

metadata = pd.read_csv(METADATA_FILE)

print("\nLoading embedding matrix...")

embeddings = np.load(
    EMBEDDINGS_FILE,
    mmap_mode="r"
)

print("Full embedding matrix:", embeddings.shape)

# The original C5 subcluster assignments are our reference.
required_c5_columns = {"link", "subcluster"}

if not required_c5_columns.issubset(c5.columns):
    raise ValueError(
        f"C5 assignment file must contain {required_c5_columns}. "
        f"Found: {list(c5.columns)}"
    )

if "link" not in metadata.columns:
    raise ValueError("Embedding metadata has no 'link' column.")

if c5["link"].duplicated().any():
    raise ValueError("Duplicate article links found in C5 assignments.")

if metadata["link"].duplicated().any():
    raise ValueError("Duplicate article links found in embedding metadata.")

# Map each C5 article to its corresponding embedding row.
metadata_positions = pd.Series(
    np.arange(len(metadata)),
    index=metadata["link"]
)

c5["embedding_position"] = c5["link"].map(
    metadata_positions
)

if c5["embedding_position"].isna().any():
    missing = c5["embedding_position"].isna().sum()
    raise ValueError(
        f"{missing} C5 articles could not be matched to embeddings."
    )

positions = c5["embedding_position"].to_numpy(dtype=int)

X = embeddings[positions]

# Original seed-42 cluster assignments.
baseline_labels = c5["subcluster"].to_numpy(dtype=int)

baseline_clusters = np.sort(
    np.unique(baseline_labels)
)

if len(baseline_clusters) != N_CLUSTERS:
    raise ValueError(
        f"Expected {N_CLUSTERS} original clusters, "
        f"found {len(baseline_clusters)}."
    )

print("\nC5 embedding matrix:", X.shape)

print("\nOriginal baseline cluster sizes:")

print(
    pd.Series(baseline_labels)
    .value_counts()
    .sort_index()
)


# ============================================================
# LABEL ALIGNMENT
# ============================================================

def align_labels_to_baseline(predicted, baseline):
    """
    Cluster numbers are arbitrary. Use the Hungarian algorithm
    to map each newly generated cluster to the original baseline
    cluster with which it has the greatest overlap.
    """

    predicted_clusters = np.sort(np.unique(predicted))
    baseline_clusters = np.sort(np.unique(baseline))

    overlap = np.zeros(
        (len(predicted_clusters), len(baseline_clusters)),
        dtype=int
    )

    for i, predicted_cluster in enumerate(predicted_clusters):
        for j, baseline_cluster in enumerate(baseline_clusters):
            overlap[i, j] = np.sum(
                (predicted == predicted_cluster)
                & (baseline == baseline_cluster)
            )

    row_indices, column_indices = linear_sum_assignment(
        -overlap
    )

    mapping = {}

    for row, column in zip(row_indices, column_indices):
        mapping[predicted_clusters[row]] = baseline_clusters[column]

    aligned = np.array(
        [mapping[label] for label in predicted],
        dtype=int
    )

    return aligned, mapping, overlap


# ============================================================
# RUN FIVE MODELS
# ============================================================

run_assignments = {}

ari_results = []
alignment_results = []

for seed in SEEDS:

    print("\n" + "=" * 65)
    print(f"RUNNING C5 MODEL WITH SEED {seed}")
    print("=" * 65)

    model = MiniBatchKMeans(
        n_clusters=N_CLUSTERS,
        random_state=seed,
        batch_size=BATCH_SIZE,
        max_iter=MAX_ITER,
        n_init=N_INIT
    )

    predicted = model.fit_predict(X)

    print("\nRaw cluster sizes:")

    print(
        pd.Series(predicted)
        .value_counts()
        .sort_index()
    )

    aligned, mapping, overlap = align_labels_to_baseline(
        predicted,
        baseline_labels
    )

    run_assignments[seed] = aligned

    ari = adjusted_rand_score(
        baseline_labels,
        predicted
    )

    agreement = np.mean(
        aligned == baseline_labels
    )

    ari_results.append({
        "seed": seed,
        "ari_vs_original_baseline": ari,
        "article_agreement_with_baseline": agreement
    })

    for new_label, original_label in mapping.items():
        alignment_results.append({
            "seed": seed,
            "new_cluster_label": int(new_label),
            "aligned_original_cluster": int(original_label)
        })

    print("\nLabel alignment:", mapping)
    print(f"ARI vs original baseline: {ari:.4f}")
    print(f"Article agreement: {agreement:.4f}")


# ============================================================
# ARTICLE-LEVEL TRANSITION TABLE
# ============================================================

print("\nBuilding article-level transition table...")

results = c5.copy()

results["baseline_cluster"] = baseline_labels

for seed in SEEDS:
    results[f"seed_{seed}"] = run_assignments[seed]

run_columns = [
    f"seed_{seed}" for seed in SEEDS
]

# Number of runs that agree with the original assignment.
results["runs_matching_baseline"] = (
    results[run_columns]
    .eq(results["baseline_cluster"], axis=0)
    .sum(axis=1)
)

# Number of distinct cluster assignments across the five runs.
results["distinct_run_clusters"] = (
    results[run_columns]
    .nunique(axis=1)
)

# An article is stable if all five runs assign it to the same
# aligned cluster.
results["stable_across_all_runs"] = (
    results["distinct_run_clusters"] == 1
)

# An article is unstable if it moves between clusters.
results["changes_cluster"] = (
    results["distinct_run_clusters"] > 1
)

# A readable representation of the five assignments.
results["transition_pattern"] = results[run_columns].apply(
    lambda row: " -> ".join(str(int(value)) for value in row),
    axis=1
)

# Add article metadata for easier inspection.
metadata_columns = [
    column for column in [
        "link",
        "date",
        "title_original",
        "category",
        "year",
        "month"
    ]
    if column in metadata.columns
]

metadata_for_merge = metadata[metadata_columns].drop_duplicates(
    subset=["link"]
)

results = results.drop(
    columns=[
        column for column in metadata_columns
        if column in results.columns and column != "link"
    ],
    errors="ignore"
)

results = results.merge(
    metadata_for_merge,
    on="link",
    how="left"
)

# Save the full article-level table.
results.to_csv(
    OUTPUT_DIR / "c5_article_transitions.csv",
    index=False
)


# ============================================================
# STABLE AND UNSTABLE ARTICLE FILES
# ============================================================

stable_articles = results[
    results["stable_across_all_runs"]
].copy()

unstable_articles = results[
    results["changes_cluster"]
].copy()

stable_articles.to_csv(
    OUTPUT_DIR / "c5_stable_articles.csv",
    index=False
)

unstable_articles.to_csv(
    OUTPUT_DIR / "c5_unstable_articles.csv",
    index=False
)


# ============================================================
# TRANSITION COUNTS
# ============================================================

print("\nCalculating transition counts...")

transition_records = []

for seed in SEEDS:

    column = f"seed_{seed}"

    counts = pd.crosstab(
        results["baseline_cluster"],
        results[column]
    )

    for original_cluster in baseline_clusters:
        for destination_cluster in baseline_clusters:

            count = int(
                counts.loc[original_cluster, destination_cluster]
                if (
                    original_cluster in counts.index
                    and destination_cluster in counts.columns
                )
                else 0
            )

            transition_records.append({
                "seed": seed,
                "original_cluster": int(original_cluster),
                "destination_cluster": int(destination_cluster),
                "article_count": count
            })

transition_table = pd.DataFrame(transition_records)

transition_table.to_csv(
    OUTPUT_DIR / "c5_cluster_transition_counts.csv",
    index=False
)


# ============================================================
# SUMMARY BY ORIGINAL CLUSTER
# ============================================================

summary_records = []

for cluster in baseline_clusters:

    subset = results[
        results["baseline_cluster"] == cluster
    ]

    summary_records.append({
        "baseline_cluster": int(cluster),
        "article_count": len(subset),
        "stable_across_all_runs": int(
            subset["stable_across_all_runs"].sum()
        ),
        "unstable_across_runs": int(
            subset["changes_cluster"].sum()
        ),
        "stable_percentage": (
            subset["stable_across_all_runs"].mean() * 100
        ),
        "mean_runs_matching_baseline": (
            subset["runs_matching_baseline"].mean()
        ),
        "mean_distinct_run_clusters": (
            subset["distinct_run_clusters"].mean()
        )
    })

cluster_summary = pd.DataFrame(summary_records)

cluster_summary.to_csv(
    OUTPUT_DIR / "c5_transition_summary_by_cluster.csv",
    index=False
)


# ============================================================
# MODEL AND ALIGNMENT SUMMARIES
# ============================================================

ari_summary = pd.DataFrame(ari_results)

ari_summary.to_csv(
    OUTPUT_DIR / "c5_transition_model_stability.csv",
    index=False
)

pd.DataFrame(alignment_results).to_csv(
    OUTPUT_DIR / "c5_label_alignment.csv",
    index=False
)


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 65)
print("C5 TRANSITION ANALYSIS COMPLETE")
print("=" * 65)

print("\nMODEL AGREEMENT WITH ORIGINAL BASELINE")

print(ari_summary.to_string(index=False))

print("\nSTABILITY BY ORIGINAL C5 SUBCLUSTER")

print(cluster_summary.to_string(index=False))

print("\nOVERALL ARTICLE TRANSITION SUMMARY")

print(
    "Total articles:",
    len(results)
)

print(
    "Stable across all five runs:",
    int(results["stable_across_all_runs"].sum())
)

print(
    "Unstable across runs:",
    int(results["changes_cluster"].sum())
)

print(
    "Stable percentage:",
    round(
        results["stable_across_all_runs"].mean() * 100,
        2
    )
)

print("\nOUTPUT FILES:")

for file in sorted(OUTPUT_DIR.glob("*.csv")):
    print(file.name)

print("\nSaved to:")
print(OUTPUT_DIR)
