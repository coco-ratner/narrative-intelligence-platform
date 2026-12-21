
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.optimize import linear_sum_assignment

# ============================================================
# CONFIGURATION
# ============================================================

BASE = Path("data/processed")

C3_DIR = Path("data/processed/full_corpus_inspection/c3_secondary_clustering")
C5_DIR = Path("data/processed/full_corpus_inspection/c5_secondary_clustering")

OUTPUT_DIR = Path("data/evaluation/narrative_pilot")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
ARTICLES_PER_YEAR = 25

YEARS = [2022, 2023, 2024, 2025]

TARGETS = [
    {"name": "C3.0", "primary": 3, "subcluster": 0},
    {"name": "C3.1", "primary": 3, "subcluster": 1},
    {"name": "C5.0", "primary": 5, "subcluster": 0},
]

# ============================================================
# LOAD SOURCE FILES
# ============================================================

print("=" * 70)
print("LOADING ARTICLE DATA")
print("=" * 70)

articles = pd.read_csv(BASE / "preprocessed_articles.csv")

c3 = pd.read_csv(
    C3_DIR / "c3_subclustered_articles.csv"
)

c3_stability = pd.read_csv(
    C3_DIR / "stability_validation/c3_article_stability_scores.csv"
)

c5 = pd.read_csv(
    C5_DIR / "c5_subclustered_articles.csv"
)

c5_transitions = pd.read_csv(
    C5_DIR / "transition_analysis/c5_article_transitions.csv"
)

# Normalize URLs for reliable matching.
for df in [articles, c3, c3_stability, c5, c5_transitions]:
    df["link"] = df["link"].astype(str).str.strip()

# Check for duplicate URLs.
for name, df in [
    ("Articles", articles),
    ("C3 assignments", c3),
    ("C3 stability", c3_stability),
    ("C5 assignments", c5),
    ("C5 transitions", c5_transitions),
]:
    if df["link"].duplicated().any():
        raise ValueError(f"Duplicate article URLs found in {name}")

print(f"Full article corpus: {len(articles):,}")
print(f"C3 assignments: {len(c3):,}")
print(f"C5 assignments: {len(c5):,}")

# ============================================================
# RECALCULATE C3 ARTICLE STABILITY
# ============================================================

print("\nCalculating C3 stability from seed assignments...")

def align_labels_to_baseline(df, baseline_col, run_cols):
    """
    Align each alternative run's cluster labels to the
    baseline using the Hungarian algorithm.
    """

    result = df.copy()
    baseline = result[baseline_col].astype(int)

    for col in run_cols:
        run = result[col].astype(int)

        contingency = pd.crosstab(baseline, run)

        row_ind, col_ind = linear_sum_assignment(
            -contingency.to_numpy()
        )

        mapping = {
            contingency.columns[j]: contingency.index[i]
            for i, j in zip(row_ind, col_ind)
        }

        result[col + "_aligned"] = run.map(mapping)

    return result


c3_run_columns = [
    "seed_21",
    "seed_84",
    "seed_123",
    "seed_2026",
]

c3_stability = align_labels_to_baseline(
    c3_stability,
    "baseline_subcluster",
    c3_run_columns,
)

aligned_columns = [
    col + "_aligned" for col in c3_run_columns
]

c3_stability["article_agreement_recalculated"] = (
    c3_stability[aligned_columns]
    .eq(c3_stability["baseline_subcluster"], axis=0)
    .mean(axis=1)
)

c3_stability["stable_all_four_alternatives"] = (
    c3_stability[aligned_columns]
    .eq(c3_stability["baseline_subcluster"], axis=0)
    .all(axis=1)
)

c3_stability = c3_stability[
    [
        "link",
        "article_agreement_recalculated",
        "stable_all_four_alternatives",
        "stability_category",
    ]
]

# ============================================================
# PREPARE C5 STABILITY
# ============================================================

print("Preparing C5 transition stability...")

c5_stability = c5_transitions[
    [
        "link",
        "runs_matching_baseline",
        "stable_across_all_runs",
        "distinct_run_clusters",
        "transition_pattern",
    ]
].copy()

# Five alternative runs are compared with the saved baseline.
c5_stability["article_agreement_recalculated"] = (
    c5_stability["runs_matching_baseline"] / 5
)

c5_stability = c5_stability.rename(
    columns={
        "stable_across_all_runs":
            "stable_all_five_alternatives"
    }
)

# ============================================================
# BUILD EACH SUBCLUSTER SAMPLE
# ============================================================

samples = []

for target in TARGETS:

    name = target["name"]
    primary = target["primary"]
    subcluster = target["subcluster"]

    print("\n" + "=" * 70)
    print(f"BUILDING SAMPLE: {name}")
    print("=" * 70)

    if primary == 3:
        assignments = c3[
            (c3["cluster"] == primary)
            & (c3["subcluster"] == subcluster)
        ].copy()

        assignments = assignments.merge(
            c3_stability,
            on="link",
            how="left",
            validate="one_to_one",
        )

    else:
        assignments = c5[
            (c5["cluster"] == primary)
            & (c5["subcluster"] == subcluster)
        ].copy()

        assignments = assignments.merge(
            c5_stability,
            on="link",
            how="left",
            validate="one_to_one",
        )

    # Attach original article text and metadata.
    assignments = assignments.merge(
        articles[
            [
                "link",
                "text_original",
                "text_ukrainian",
                "analysis_text",
                "title_ukrainian",
            ]
        ],
        on="link",
        how="left",
        validate="one_to_one",
    )

    # Check text availability.
    assignments = assignments.dropna(
        subset=["analysis_text"]
    )

    assignments = assignments[
        assignments["analysis_text"].str.strip().ne("")
    ].copy()

    selected_years = []

    for year in YEARS:

        yearly = assignments[
            assignments["year"] == year
        ]

        if len(yearly) < ARTICLES_PER_YEAR:
            raise ValueError(
                f"{name}: Only {len(yearly)} articles available "
                f"for {year}; need {ARTICLES_PER_YEAR}."
            )

        selected = yearly.sample(
            n=ARTICLES_PER_YEAR,
            random_state=RANDOM_SEED + year,
        )

        selected_years.append(selected)

    sample = pd.concat(
        selected_years,
        ignore_index=True,
    )

    sample["pilot_group"] = name

    samples.append(sample)

    print(f"Selected articles: {len(sample)}")
    print(sample.groupby("year").size().to_string())

# ============================================================
# COMBINE AND VALIDATE
# ============================================================

pilot = pd.concat(samples, ignore_index=True)

pilot = pilot.sort_values(
    ["pilot_group", "year", "date"]
).reset_index(drop=True)

if len(pilot) != 300:
    raise ValueError(
        f"Expected 300 articles but obtained {len(pilot)}"
    )

if pilot["link"].duplicated().any():
    raise ValueError("Duplicate URLs in final pilot sample.")

if pilot["analysis_text"].isna().any():
    raise ValueError("Missing article text in final pilot.")

# ============================================================
# SAVE OUTPUTS
# ============================================================

output_file = OUTPUT_DIR / "narrative_pilot_300.csv"

pilot.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig",
)

summary = (
    pilot.groupby(["pilot_group", "year"])
    .agg(
        article_count=("link", "count"),
        mean_stability=("article_agreement_recalculated", "mean"),
    )
    .reset_index()
)

summary_file = OUTPUT_DIR / "narrative_pilot_summary.csv"

summary.to_csv(
    summary_file,
    index=False,
    encoding="utf-8-sig",
)

print("\n" + "=" * 70)
print("PILOT DATASET COMPLETE")
print("=" * 70)

print(f"Total articles: {len(pilot)}")
print(f"Unique URLs: {pilot['link'].nunique()}")

print("\nArticles per subcluster:")
print(pilot.groupby("pilot_group").size().to_string())

print("\nArticles per year:")
print(
    pilot.groupby(["pilot_group", "year"])
    .size()
    .to_string()
)

print("\nOutput files:")
print(output_file)
print(summary_file)

print("\nAnalysis complete.")
