import pandas as pd
import numpy as np

from pathlib import Path
from scipy.optimize import linear_sum_assignment


# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

C4_DIR = (
    ROOT
    / "data"
    / "processed"
    / "full_corpus_inspection"
    / "c4_secondary_clustering"
)

INPUT_DIR = C4_DIR / "stability_validation"

OUTPUT_DIR = INPUT_DIR / "article_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALTERNATIVE_SEEDS = [21, 84, 123, 2026]


# --------------------------------------------------
# 2. LOAD ARTICLE ASSIGNMENTS
# --------------------------------------------------

print("Loading article-level assignments...")

df = pd.read_csv(
    INPUT_DIR / "c4_stability_article_assignments.csv"
)

required_columns = [
    "link",
    "original_subcluster"
] + [
    f"seed_{seed}" for seed in ALTERNATIVE_SEEDS
]

missing = [
    column for column in required_columns
    if column not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )

if df["link"].duplicated().any():
    raise ValueError("Duplicate article links found.")

print(f"Articles loaded: {len(df):,}")


# --------------------------------------------------
# 3. ALIGN ALTERNATIVE LABELS TO ORIGINAL LABELS
# --------------------------------------------------

original = df["original_subcluster"].to_numpy()

aligned_assignments = {}

print("\nAligning cluster labels...")

for seed in ALTERNATIVE_SEEDS:

    alternative = df[f"seed_{seed}"].to_numpy()

    contingency = np.zeros((3, 3), dtype=int)

    for alt_label in range(3):
        for original_label in range(3):

            contingency[alt_label, original_label] = np.sum(
                (alternative == alt_label)
                & (original == original_label)
            )

    row_indices, col_indices = linear_sum_assignment(
        -contingency
    )

    label_mapping = {
        alt_label: original_label
        for alt_label, original_label
        in zip(row_indices, col_indices)
    }

    aligned = np.array([
        label_mapping[label]
        for label in alternative
    ])

    aligned_assignments[seed] = aligned

    agreement = np.mean(aligned == original)

    print(
        f"Seed {seed}: "
        f"overall agreement = {agreement:.4f}"
    )

    print(f"Label mapping: {label_mapping}")


# --------------------------------------------------
# 4. CALCULATE ARTICLE-LEVEL AGREEMENT
# --------------------------------------------------

print("\nCalculating article-level stability...")

agreement_matrix = np.column_stack([
    aligned_assignments[seed] == original
    for seed in ALTERNATIVE_SEEDS
])

df["article_agreement"] = agreement_matrix.mean(axis=1)

df["stability_category"] = pd.cut(
    df["article_agreement"],
    bins=[-0.001, 0.25, 0.50, 0.75, 1.001],
    labels=[
        "Low stability",
        "Moderate stability",
        "High stability",
        "Very high stability"
    ]
)

for seed in ALTERNATIVE_SEEDS:
    df[f"seed_{seed}_aligned"] = aligned_assignments[seed]


# --------------------------------------------------
# 5. SAVE ARTICLE-LEVEL RESULTS
# --------------------------------------------------

article_output = OUTPUT_DIR / "c4_article_stability_scores.csv"

df.to_csv(
    article_output,
    index=False
)


# --------------------------------------------------
# 6. SUMMARIZE STABILITY BY SUBCLUSTER
# --------------------------------------------------

print("\nSummarizing stability by original subcluster...")

summary_rows = []

for cluster in sorted(np.unique(original.astype(int))):

    subset = df[df["original_subcluster"] == cluster]

    counts = subset["stability_category"].value_counts()

    summary_rows.append({
        "subcluster": cluster,
        "article_count": len(subset),
        "mean_agreement": subset["article_agreement"].mean(),
        "median_agreement": subset["article_agreement"].median(),
        "low_stability": counts.get("Low stability", 0),
        "moderate_stability": counts.get("Moderate stability", 0),
        "high_stability": counts.get("High stability", 0),
        "very_high_stability": counts.get(
            "Very high stability", 0
        )
    })

summary_df = pd.DataFrame(summary_rows)

summary_df.to_csv(
    OUTPUT_DIR / "c4_subcluster_stability_summary.csv",
    index=False
)


# --------------------------------------------------
# 7. OVERALL STABILITY DISTRIBUTION
# --------------------------------------------------

overall_counts = (
    df["stability_category"]
    .value_counts()
    .reindex([
        "Low stability",
        "Moderate stability",
        "High stability",
        "Very high stability"
    ], fill_value=0)
)

print("\n" + "=" * 70)
print("C4 ARTICLE-LEVEL STABILITY")
print("=" * 70)

print("\nStability by original subcluster:")
print(summary_df.to_string(index=False))

print("\nOverall stability distribution:")

for category, count in overall_counts.items():

    percentage = count / len(df) * 100

    print(
        f"{category}: {count:,} "
        f"({percentage:.2f}%)"
    )

print(
    f"\nOverall mean article agreement: "
    f"{df['article_agreement'].mean():.4f}"
)


# --------------------------------------------------
# 8. DISPLAY LEAST STABLE ARTICLES
# --------------------------------------------------

print("\n" + "=" * 70)
print("LEAST STABLE ARTICLES BY SUBCLUSTER")
print("=" * 70)

for cluster in sorted(np.unique(original.astype(int))):

    subset = (
        df[df["original_subcluster"] == cluster]
        .sort_values("article_agreement")
        .head(10)
    )

    print(f"\nC4.{cluster}")

    for _, row in subset.iterrows():

        print(
            f"Agreement: {row['article_agreement']:.2f} | "
            f"Headline: {row['link']}"
        )


# --------------------------------------------------
# 9. FINAL OUTPUT
# --------------------------------------------------

print("\n" + "=" * 70)
print("ARTICLE-LEVEL STABILITY ANALYSIS COMPLETE")
print("=" * 70)

print("\nFiles saved to:")
print(OUTPUT_DIR)