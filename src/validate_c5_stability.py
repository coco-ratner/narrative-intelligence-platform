
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import confusion_matrix

from scipy.optimize import linear_sum_assignment


BASE = Path("data/processed")

INPUT = (
    BASE / "full_corpus_inspection"
    / "c5_secondary_clustering"
    / "c5_subclustered_articles.csv"
)

METADATA = BASE / "full_corpus_embedding_metadata.csv"
EMBEDDINGS = BASE / "full_corpus_embeddings.npy"

OUTPUT = (
    BASE / "full_corpus_inspection"
    / "c5_secondary_clustering"
    / "stability_validation"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

SEEDS = [21, 42, 84, 123, 2026]
K = 3

BATCH_SIZE = 2048
MAX_ITER = 100
N_INIT = 10


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading C5 assignments...")

df = pd.read_csv(INPUT)

print("Loading embedding metadata...")

metadata = pd.read_csv(METADATA)

positions = pd.Series(
    np.arange(len(metadata)),
    index=metadata["link"]
)

mapped = df["link"].map(positions)

if mapped.isna().any():
    raise ValueError("Some C5 articles have no embedding.")

print("Loading embeddings...")

embeddings = np.load(
    EMBEDDINGS,
    mmap_mode="r"
)

X = np.asarray(
    embeddings[mapped.to_numpy(dtype=int)],
    dtype=np.float32
)

print("C5 embedding matrix:", X.shape)


# --------------------------------------------------
# FIT MODELS
# --------------------------------------------------

runs = {}

for seed in SEEDS:

    print("\n" + "=" * 65)
    print(f"RUNNING C5 MODEL WITH SEED {seed}")
    print("=" * 65)

    model = MiniBatchKMeans(
        n_clusters=K,
        batch_size=BATCH_SIZE,
        max_iter=MAX_ITER,
        n_init=N_INIT,
        random_state=seed
    )

    labels = model.fit_predict(X)

    runs[seed] = labels

    print("Subcluster sizes:")

    print(
        pd.Series(labels)
        .value_counts()
        .sort_index()
        .to_string()
    )


# --------------------------------------------------
# COMPARE EACH RUN TO ORIGINAL SEED 42
# --------------------------------------------------

baseline = runs[42]

ari_results = []

for seed in SEEDS:

    score = adjusted_rand_score(
        baseline,
        runs[seed]
    )

    ari_results.append({
        "seed": seed,
        "ari_vs_seed42": score
    })

ari_df = pd.DataFrame(ari_results)

ari_df.to_csv(
    OUTPUT / "c5_stability_ari.csv",
    index=False
)


# --------------------------------------------------
# PAIRWISE ARI BETWEEN ALTERNATIVE RUNS
# --------------------------------------------------

alternative_seeds = [
    seed for seed in SEEDS if seed != 42
]

pairwise_results = []

for i, seed_a in enumerate(alternative_seeds):

    for seed_b in alternative_seeds[i + 1:]:

        score = adjusted_rand_score(
            runs[seed_a],
            runs[seed_b]
        )

        pairwise_results.append({
            "seed_a": seed_a,
            "seed_b": seed_b,
            "ari": score
        })

pairwise_df = pd.DataFrame(pairwise_results)

pairwise_df.to_csv(
    OUTPUT / "c5_stability_pairwise_ari.csv",
    index=False
)


# --------------------------------------------------
# ALIGN CLUSTER LABELS
# --------------------------------------------------

print("\nAligning alternative cluster labels...")

aligned_runs = {}

for seed in alternative_seeds:

    matrix = confusion_matrix(
        baseline,
        runs[seed],
        labels=[0, 1, 2]
    )

    row_ind, col_ind = linear_sum_assignment(
        -matrix
    )

    mapping = {
        run_label: baseline_label
        for baseline_label, run_label
        in zip(row_ind, col_ind)
    }

    aligned = np.array([
        mapping[label] for label in runs[seed]
    ])

    aligned_runs[seed] = aligned


# --------------------------------------------------
# ARTICLE-LEVEL AGREEMENT
# --------------------------------------------------

print("\nCalculating article-level agreement...")

alternative_matrix = np.column_stack([
    aligned_runs[seed]
    for seed in alternative_seeds
])

agreement = np.mean(
    alternative_matrix
    == alternative_matrix[:, [0]],
    axis=1
)

df["agreement"] = agreement

def agreement_category(value):

    if value <= 0.25:
        return "Low"

    elif value <= 0.50:
        return "Moderate"

    elif value <= 0.75:
        return "High"

    return "Very high"


df["stability_category"] = df[
    "agreement"
].apply(agreement_category)


df.to_csv(
    OUTPUT / "c5_article_stability.csv",
    index=False
)


# --------------------------------------------------
# SUBCLUSTER STABILITY SUMMARY
# --------------------------------------------------

summary = (
    df.groupby("subcluster")
    .agg(
        article_count=("link", "count"),
        mean_agreement=("agreement", "mean"),
        median_agreement=("agreement", "median"),
        low_stability=(
            "stability_category",
            lambda x: (x == "Low").sum()
        ),
        moderate_stability=(
            "stability_category",
            lambda x: (x == "Moderate").sum()
        ),
        high_stability=(
            "stability_category",
            lambda x: (x == "High").sum()
        ),
        very_high_stability=(
            "stability_category",
            lambda x: (x == "Very high").sum()
        )
    )
    .reset_index()
)

summary["low_stability_pct"] = (
    summary["low_stability"]
    / summary["article_count"] * 100
)

summary.to_csv(
    OUTPUT / "c5_stability_summary.csv",
    index=False
)


# --------------------------------------------------
# PRINT RESULTS
# --------------------------------------------------

print("\n" + "=" * 65)
print("ARI AGAINST ORIGINAL SEED 42")
print("=" * 65)

print(ari_df.round(4).to_string(index=False))

print("\n" + "=" * 65)
print("PAIRWISE ARI BETWEEN ALTERNATIVE RUNS")
print("=" * 65)

print(pairwise_df.round(4).to_string(index=False))

print("\n" + "=" * 65)
print("OVERALL STABILITY")
print("=" * 65)

print(f"Mean article agreement: {agreement.mean():.4f}")
print(f"Median article agreement: {np.median(agreement):.4f}")

print("\nAgreement categories:")

print(
    df["stability_category"]
    .value_counts()
    .to_string()
)

print("\n" + "=" * 65)
print("STABILITY BY C5 SUBCLUSTER")
print("=" * 65)

print(
    summary.round(4).to_string(index=False)
)

print("\nFiles saved to:", OUTPUT)
