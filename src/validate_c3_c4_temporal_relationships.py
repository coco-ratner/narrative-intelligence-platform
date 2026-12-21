
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

BASE_DIR = Path("data/processed/full_corpus_inspection/c3_c4_comparison")
OUTPUT_DIR = BASE_DIR / "temporal_validation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

COUNTS_FILE = BASE_DIR / "temporal" / "c3_c4_monthly_article_counts.csv"
SHARES_FILE = BASE_DIR / "temporal" / "c3_c4_monthly_subcluster_shares.csv"


# ---------------------------------------------------------
# LOAD AND STANDARDIZE MONTHLY DATA
# ---------------------------------------------------------

def load_monthly_data(filepath):
    df = pd.read_csv(filepath)

    # Identify the month column. Earlier exports may have
    # stored the month as the DataFrame index.
    possible_month_columns = [
        "month", "Month", "date", "Date", "Unnamed: 0"
    ]

    month_column = next(
        (col for col in possible_month_columns if col in df.columns),
        None
    )

    if month_column is not None:
        df = df.set_index(month_column)

    df.index = pd.to_datetime(df.index.astype(str), errors="coerce")
    df = df.loc[~df.index.isna()].copy()

    df.columns = df.columns.astype(str).str.strip()

    # Keep only the six C3/C4 subcluster columns.
    expected_columns = [
        "C3.0", "C3.1", "C3.2",
        "C4.0", "C4.1", "C4.2"
    ]

    missing = [col for col in expected_columns if col not in df.columns]

    if missing:
        raise ValueError(
            f"Missing expected columns in {filepath}: {missing}. "
            f"Available columns: {list(df.columns)}"
        )

    df = df[expected_columns].apply(pd.to_numeric, errors="coerce")
    df = df.sort_index()

    return df


counts = load_monthly_data(COUNTS_FILE)
shares = load_monthly_data(SHARES_FILE)

# Align both datasets to the same months.
common_months = counts.index.intersection(shares.index)

counts = counts.loc[common_months]
shares = shares.loc[common_months]

print("=" * 70)
print("C3 / C4 TEMPORAL RELATIONSHIP VALIDATION")
print("=" * 70)

print(f"\nMonths analyzed: {len(common_months)}")
print(f"Date range: {common_months.min().date()} to "
      f"{common_months.max().date()}")


# ---------------------------------------------------------
# HOLM MULTIPLE-COMPARISON CORRECTION
# ---------------------------------------------------------

def holm_adjust(p_values):
    """
    Holm-Bonferroni correction.
    Returns adjusted p-values in their original order.
    """
    p_values = np.asarray(p_values, dtype=float)
    n = len(p_values)

    order = np.argsort(p_values)
    sorted_p = p_values[order]

    adjusted_sorted = np.empty(n)
    running_max = 0.0

    for i, p in enumerate(sorted_p):
        adjusted = (n - i) * p
        running_max = max(running_max, adjusted)
        adjusted_sorted[i] = min(running_max, 1.0)

    adjusted = np.empty(n)
    adjusted[order] = adjusted_sorted

    return adjusted


# ---------------------------------------------------------
# CORRELATION CALCULATIONS
# ---------------------------------------------------------

c3_clusters = ["C3.0", "C3.1", "C3.2"]
c4_clusters = ["C4.0", "C4.1", "C4.2"]


def calculate_correlations(data, analysis_name):
    results = []

    for c3 in c3_clusters:
        for c4 in c4_clusters:

            pair = data[[c3, c4]].dropna()

            if len(pair) < 4:
                continue

            pearson_result = pearsonr(pair[c3], pair[c4])
            spearman_result = spearmanr(pair[c3], pair[c4])

            results.append({
                "analysis": analysis_name,
                "c3_subcluster": c3,
                "c4_subcluster": c4,
                "months_compared": len(pair),
                "pearson_correlation": pearson_result.statistic,
                "pearson_p_value": pearson_result.pvalue,
                "spearman_correlation": spearman_result.statistic,
                "spearman_p_value": spearman_result.pvalue
            })

    return pd.DataFrame(results)


# 1. Correlations between monthly share levels.
level_results = calculate_correlations(
    shares,
    "Monthly share levels"
)

# 2. Correlations between month-to-month share changes.
share_changes = shares.diff().dropna()

change_results = calculate_correlations(
    share_changes,
    "Month-to-month share changes"
)

# 3. Correlations between absolute monthly article counts.
count_results = calculate_correlations(
    counts,
    "Absolute monthly article counts"
)

# 4. Correlations between log-transformed article counts.
# Log transformation reduces the influence of unusually
# high-volume months.
log_counts = np.log1p(counts)

log_count_results = calculate_correlations(
    log_counts,
    "Log-transformed monthly article counts"
)


# ---------------------------------------------------------
# APPLY HOLM CORRECTION TO EACH TEST FAMILY
# ---------------------------------------------------------

def apply_holm_correction(results):
    results = results.copy()

    results["pearson_holm_p"] = holm_adjust(
        results["pearson_p_value"]
    )

    results["spearman_holm_p"] = holm_adjust(
        results["spearman_p_value"]
    )

    results["pearson_significant_holm"] = (
        results["pearson_holm_p"] < 0.05
    )

    results["spearman_significant_holm"] = (
        results["spearman_holm_p"] < 0.05
    )

    return results


all_results = pd.concat(
    [
        apply_holm_correction(level_results),
        apply_holm_correction(change_results),
        apply_holm_correction(count_results),
        apply_holm_correction(log_count_results)
    ],
    ignore_index=True
)


# ---------------------------------------------------------
# SAVE RESULTS
# ---------------------------------------------------------

output_file = OUTPUT_DIR / "c3_c4_temporal_validation_results.csv"

all_results.to_csv(output_file, index=False)


# Save month-to-month share changes for inspection.
share_changes.to_csv(
    OUTPUT_DIR / "c3_c4_monthly_share_changes.csv",
    index_label="month"
)


# Save a compact summary of the original share-level tests.
level_summary = all_results[
    all_results["analysis"] == "Monthly share levels"
].copy()

level_summary.to_csv(
    OUTPUT_DIR / "c3_c4_share_level_holm_results.csv",
    index=False
)


# ---------------------------------------------------------
# DISPLAY RESULTS
# ---------------------------------------------------------

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 180)
pd.set_option("display.max_colwidth", 35)

for analysis_name in all_results["analysis"].unique():

    subset = all_results[
        all_results["analysis"] == analysis_name
    ].copy()

    print("\n" + "=" * 70)
    print(analysis_name.upper())
    print("=" * 70)

    print(
        subset[
            [
                "c3_subcluster",
                "c4_subcluster",
                "months_compared",
                "pearson_correlation",
                "pearson_p_value",
                "pearson_holm_p",
                "spearman_correlation",
                "spearman_p_value",
                "spearman_holm_p"
            ]
        ].round(4).to_string(index=False)
    )


print("\n" + "=" * 70)
print("FILES SAVED")
print("=" * 70)

print(output_file)
print(OUTPUT_DIR / "c3_c4_monthly_share_changes.csv")
print(OUTPUT_DIR / "c3_c4_share_level_holm_results.csv")

print("\nIMPORTANT:")
print(
    "Holm correction addresses multiple comparisons, but does not "
    "correct for serial dependence or other time-series effects."
)
