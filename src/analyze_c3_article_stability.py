
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.optimize import linear_sum_assignment


PROJECT_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_DIR / "data" / "processed"
    / "full_corpus_inspection"
    / "c3_secondary_clustering"
    / "stability_validation"
    / "c3_stability_article_assignments.csv"
)

OUTPUT_DIR = INPUT_FILE.parent
K = 3

df = pd.read_csv(INPUT_FILE)

baseline = df["baseline_subcluster"].to_numpy()

seed_columns = [
    col for col in df.columns
    if col.startswith("seed_")
]

aligned_assignments = {}

print("\nALIGNING CLUSTER LABELS")

for column in seed_columns:

    predicted = df[column].to_numpy()

    # Rows = original clusters; columns = new clusters.
    contingency = np.zeros((K, K), dtype=int)

    for original_label in range(K):
        for predicted_label in range(K):
            contingency[original_label, predicted_label] = np.sum(
                (baseline == original_label)
                & (predicted == predicted_label)
            )

    # Find the label mapping that maximizes article overlap.
    row_indices, col_indices = linear_sum_assignment(
        -contingency
    )

    mapping = {
        predicted_label: original_label
        for original_label, predicted_label
        in zip(row_indices, col_indices)
    }

    aligned = np.array([
        mapping[label] for label in predicted
    ])

    aligned_assignments[column] = aligned

    agreement = np.mean(aligned == baseline)

    print(
        f"{column}: aligned article agreement = "
        f"{agreement:.4f}"
    )


# ============================================================
# ARTICLE-LEVEL STABILITY
# ============================================================

aligned_df = pd.DataFrame(aligned_assignments)

# Exclude seed 42 because it reproduces the original model.
independent_columns = [
    "seed_21",
    "seed_84",
    "seed_123",
    "seed_2026"
]

article_agreement = (
    aligned_df[independent_columns].to_numpy()
    == baseline[:, None]
).mean(axis=1)

df["baseline_subcluster"] = baseline
df["agreement_with_baseline"] = article_agreement

df["stability_category"] = pd.cut(
    article_agreement,
    bins=[-0.01, 0.25, 0.50, 0.75, 1.01],
    labels=[
        "Low stability",
        "Moderate stability",
        "High stability",
        "Very high stability"
    ]
)

df.to_csv(
    OUTPUT_DIR / "c3_article_stability_scores.csv",
    index=False
)


# ============================================================
# SUBCLUSTER-LEVEL SUMMARY
# ============================================================

summary = (
    df.groupby("baseline_subcluster", observed=False)
    .agg(
        article_count=("link", "count"),
        mean_agreement=("agreement_with_baseline", "mean"),
        median_agreement=("agreement_with_baseline", "median"),
        low_stability_articles=(
    "agreement_with_baseline",
    lambda x: int((x <= 0.25).sum())
),
        very_high_stability_articles=(
            "agreement_with_baseline",
            lambda x: int((x >= 0.80).sum())
        )
    )
    .reset_index()
)

summary["low_stability_share"] = (
    summary["low_stability_articles"]
    / summary["article_count"]
)

summary.to_csv(
    OUTPUT_DIR / "c3_subcluster_stability_summary.csv",
    index=False
)


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 65)
print("ARTICLE-LEVEL C3 STABILITY")
print("=" * 65)

print("\nSUBCLUSTER SUMMARY")
print(summary.to_string(index=False))

print("\nARTICLE STABILITY DISTRIBUTION")
print(
    df["stability_category"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nLOWEST-STABILITY ARTICLES")

print(
    df.sort_values("agreement_with_baseline")
    [["link", "baseline_subcluster",
      "agreement_with_baseline", "stability_category"]]
    .head(15)
    .to_string(index=False)
)

print("\nResults saved to:")
print(OUTPUT_DIR)
