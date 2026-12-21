
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

BASE_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "full_corpus_inspection"
)

OUTPUT_DIR = BASE_DIR / "cross_cluster_stability"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [21, 42, 84, 123, 2026]

# Seed 42 is the original baseline in the C3/C4 analyses.
# Compare the same four alternative seeds across all clusters.
ALTERNATIVE_SEEDS = [21, 84, 123, 2026]

CONFIG = {
    "C3": {
        "file": (
            BASE_DIR
            / "c3_secondary_clustering"
            / "stability_validation"
            / "c3_stability_article_assignments.csv"
        ),
        "baseline_column": "baseline_subcluster",
        "method": "N_INIT=3 original stability analysis"
    },

    "C4": {
        "file": (
            BASE_DIR
            / "c4_secondary_clustering"
            / "stability_validation"
            / "c4_stability_article_assignments.csv"
        ),
        "baseline_column": "original_subcluster",
        "method": "N_INIT=3 original stability analysis"
    },

    "C5": {
        "file": (
            BASE_DIR
            / "c5_secondary_clustering"
            / "transition_analysis"
            / "c5_article_transitions.csv"
        ),
        "baseline_column": "baseline_cluster",
        "method": "N_INIT=10 transition analysis"
    }
}


# ============================================================
# LABEL ALIGNMENT
# ============================================================

def align_to_baseline(predicted, baseline):
    """
    Align arbitrary cluster labels to the original baseline
    using maximum overlap and the Hungarian algorithm.
    """

    predicted = np.asarray(predicted)
    baseline = np.asarray(baseline)

    predicted_labels = np.sort(np.unique(predicted))
    baseline_labels = np.sort(np.unique(baseline))

    if len(predicted_labels) != len(baseline_labels):
        raise ValueError(
            "The number of predicted clusters does not match "
            "the number of baseline clusters."
        )

    overlap = np.zeros(
        (len(predicted_labels), len(baseline_labels)),
        dtype=int
    )

    for i, pred_label in enumerate(predicted_labels):
        for j, base_label in enumerate(baseline_labels):
            overlap[i, j] = np.sum(
                (predicted == pred_label)
                & (baseline == base_label)
            )

    rows, columns = linear_sum_assignment(-overlap)

    mapping = {
        predicted_labels[row]: baseline_labels[column]
        for row, column in zip(rows, columns)
    }

    aligned = np.array(
        [mapping[label] for label in predicted]
    )

    return aligned, mapping


# ============================================================
# LOAD AND VALIDATE ASSIGNMENTS
# ============================================================

def load_cluster(name, config):

    path = config["file"]

    print("\n" + "=" * 65)
    print(f"LOADING {name}")
    print("=" * 65)

    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {name} assignment file:\n{path}"
        )

    df = pd.read_csv(path)

    baseline_column = config["baseline_column"]

    required_columns = {
        baseline_column,
        *[f"seed_{seed}" for seed in SEEDS]
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"{name} is missing required columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

    if df[list(required_columns)].isna().any().any():
        raise ValueError(
            f"{name} contains missing cluster assignments."
        )

    if "link" in df.columns and df["link"].duplicated().any():
        raise ValueError(
            f"{name} contains duplicate article links."
        )

    baseline = df[baseline_column].to_numpy(dtype=int)

    aligned_runs = {}

    alignment_records = []

    for seed in SEEDS:

        column = f"seed_{seed}"

        predicted = df[column].to_numpy(dtype=int)

        aligned, mapping = align_to_baseline(
            predicted,
            baseline
        )

        aligned_runs[seed] = aligned

        agreement = np.mean(aligned == baseline)

        ari = adjusted_rand_score(
            baseline,
            predicted
        )

        alignment_records.append({
            "primary_cluster": name,
            "seed": seed,
            "ari_vs_baseline": ari,
            "article_agreement_with_baseline": agreement
        })

    print("Articles:", len(df))
    print("Baseline cluster sizes:")
    print(
        pd.Series(baseline)
        .value_counts()
        .sort_index()
        .to_string()
    )

    return df, baseline, aligned_runs, alignment_records


# ============================================================
# METRIC CALCULATIONS
# ============================================================

overall_records = []
subcluster_records = []
pairwise_records = []
seed_records = []
alignment_records_all = []

for name, config in CONFIG.items():

    df, baseline, aligned_runs, alignments = load_cluster(
        name,
        config
    )

    alignment_records_all.extend(alignments)

    # --------------------------------------------------------
    # Article-level agreement across four alternative seeds
    # --------------------------------------------------------

    alternative_matrix = np.column_stack([
        aligned_runs[seed]
        for seed in ALTERNATIVE_SEEDS
    ])

    matches_baseline = (
        alternative_matrix == baseline[:, None]
    )

    article_agreement = matches_baseline.mean(axis=1)

    stable_all_four = (
        matches_baseline.all(axis=1)
    )

    # --------------------------------------------------------
    # Mean pairwise ARI across the four alternative seeds
    # --------------------------------------------------------

    ari_values = []

    for seed_a, seed_b in combinations(
        ALTERNATIVE_SEEDS, 2
    ):

        ari = adjusted_rand_score(
            aligned_runs[seed_a],
            aligned_runs[seed_b]
        )

        ari_values.append(ari)

        pairwise_records.append({
            "primary_cluster": name,
            "seed_a": seed_a,
            "seed_b": seed_b,
            "ari": ari
        })

    mean_pairwise_ari = float(np.mean(ari_values))

    # --------------------------------------------------------
    # Overall summary
    # --------------------------------------------------------

    overall_records.append({
        "primary_cluster": name,
        "article_count": len(df),
        "mean_pairwise_ari": mean_pairwise_ari,
        "mean_article_agreement": float(
            article_agreement.mean()
        ),
        "stable_across_all_four_alternatives_pct": float(
            stable_all_four.mean() * 100
        ),
        "unstable_article_count": int(
            (~stable_all_four).sum()
        ),
        "method": config["method"]
    })

    # --------------------------------------------------------
    # Per-seed agreement with baseline
    # --------------------------------------------------------

    for seed in ALTERNATIVE_SEEDS:

        agreement = np.mean(
            aligned_runs[seed] == baseline
        )

        seed_records.append({
            "primary_cluster": name,
            "seed": seed,
            "article_agreement_with_baseline": agreement
        })

    # --------------------------------------------------------
    # Subcluster-level summary
    # --------------------------------------------------------

    for cluster in np.sort(np.unique(baseline)):

        mask = baseline == cluster

        cluster_agreement = article_agreement[mask]

        cluster_stable = stable_all_four[mask]

        subcluster_records.append({
            "primary_cluster": name,
            "subcluster": int(cluster),
            "article_count": int(mask.sum()),
            "mean_article_agreement": float(
                cluster_agreement.mean()
            ),
            "median_article_agreement": float(
                np.median(cluster_agreement)
            ),
            "stable_across_all_four_pct": float(
                cluster_stable.mean() * 100
            ),
            "unstable_article_count": int(
                (~cluster_stable).sum()
            )
        })


# ============================================================
# SAVE RESULTS
# ============================================================

overall = pd.DataFrame(overall_records)

subclusters = pd.DataFrame(subcluster_records)

pairwise = pd.DataFrame(pairwise_records)

seed_summary = pd.DataFrame(seed_records)

alignment_summary = pd.DataFrame(
    alignment_records_all
)

overall.to_csv(
    OUTPUT_DIR / "cross_cluster_stability_summary.csv",
    index=False
)

subclusters.to_csv(
    OUTPUT_DIR / "cross_cluster_subcluster_stability.csv",
    index=False
)

pairwise.to_csv(
    OUTPUT_DIR / "cross_cluster_pairwise_ari.csv",
    index=False
)

seed_summary.to_csv(
    OUTPUT_DIR / "cross_cluster_seed_agreement.csv",
    index=False
)

alignment_summary.to_csv(
    OUTPUT_DIR / "cross_cluster_alignment_diagnostics.csv",
    index=False
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("CROSS-CLUSTER STABILITY COMPARISON")
print("=" * 70)

print("\nOVERALL COMPARISON")

print(
    overall.to_string(
        index=False,
        formatters={
            "mean_pairwise_ari": "{:.4f}".format,
            "mean_article_agreement": "{:.4f}".format,
            "stable_across_all_four_alternatives_pct": "{:.2f}".format
        }
    )
)

print("\nSUBCLUSTER-LEVEL COMPARISON")

print(
    subclusters.to_string(
        index=False,
        formatters={
            "mean_article_agreement": "{:.4f}".format,
            "median_article_agreement": "{:.4f}".format,
            "stable_across_all_four_pct": "{:.2f}".format
        }
    )
)

print("\nPAIRWISE ARI")

print(
    pairwise.to_string(index=False)
)

print("\nSEED AGREEMENT WITH BASELINE")

print(
    seed_summary.to_string(index=False)
)

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nFILES CREATED:")

for file in sorted(OUTPUT_DIR.glob("*.csv")):
    print(file.name)

print("\nAnalysis complete.")
