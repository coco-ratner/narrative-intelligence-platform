
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

BASE = Path("data/processed/full_corpus_inspection")

COMPARISON_DIR = BASE / "c3_c4_comparison"
OUTPUT_DIR = COMPARISON_DIR / "temporal_validation"

COUNTS_FILE = (
    COMPARISON_DIR / "temporal" /
    "c3_c4_monthly_article_counts.csv"
)

FULL_CORPUS_FILE = (
    BASE.parent / "full_corpus_clustered_articles.csv"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

C3 = ["C3.0", "C3.1", "C3.2"]
C4 = ["C4.0", "C4.1", "C4.2"]

HAC_LAGS = 3


# ---------------------------------------------------------
# LOAD MONTHLY SUBCLUSTER COUNTS
# ---------------------------------------------------------

def load_monthly_counts(filepath):
    df = pd.read_csv(filepath)

    month_col = next(
        (
            col for col in
            ["month", "Month", "date", "Date", "Unnamed: 0"]
            if col in df.columns
        ),
        None
    )

    if month_col:
        df = df.set_index(month_col)

    df.index = pd.to_datetime(
        df.index.astype(str),
        errors="coerce"
    )

    df = df.loc[~df.index.isna()].copy()
    df.columns = df.columns.astype(str).str.strip()

    expected = C3 + C4

    missing = [c for c in expected if c not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    return df[expected].apply(
        pd.to_numeric, errors="coerce"
    ).sort_index()


subcluster_counts = load_monthly_counts(COUNTS_FILE)


# ---------------------------------------------------------
# CALCULATE TOTAL MONTHLY CORPUS VOLUME
# ---------------------------------------------------------

full = pd.read_csv(
    FULL_CORPUS_FILE,
    usecols=["date"]
)

full["date"] = pd.to_datetime(
    full["date"],
    errors="coerce"
)

full = full.dropna(subset=["date"])

full["month"] = (
    full["date"].dt.to_period("M").dt.to_timestamp()
)

total_monthly = (
    full.groupby("month")
    .size()
    .rename("total_corpus_articles")
)

# Align the complete corpus totals with C3/C4 months.
data = subcluster_counts.join(total_monthly, how="inner")

data = data.dropna()

# Confirm that subcluster counts do not exceed total volume.
if (data[C3 + C4].sum(axis=1) > data["total_corpus_articles"]).any():
    raise ValueError("Subcluster counts exceed total corpus volume.")


# ---------------------------------------------------------
# CALCULATE WHOLE-CORPUS SHARES
# ---------------------------------------------------------

for cluster in C3 + C4:
    data[f"{cluster}_corpus_share"] = (
        data[cluster] / data["total_corpus_articles"]
    )

corpus_shares = data[
    [f"{c}_corpus_share" for c in C3 + C4]
].copy()

corpus_shares.columns = C3 + C4


# ---------------------------------------------------------
# PREPARE TIME AND VOLUME CONTROLS
# ---------------------------------------------------------

time = np.arange(len(data), dtype=float)

log_total_volume = np.log1p(
    data["total_corpus_articles"].to_numpy(dtype=float)
)

controls = pd.DataFrame({
    "time_trend": time,
    "log_total_volume": log_total_volume
})

controls = sm.add_constant(controls)


# ---------------------------------------------------------
# CONTROLLED REGRESSION
# ---------------------------------------------------------

def run_controlled_analysis(outcome_data, analysis_name):

    results = []

    for c3 in C3:
        for c4 in C4:

            x = outcome_data[c3].to_numpy(dtype=float)
            y = outcome_data[c4].to_numpy(dtype=float)

            # C4 outcome controlled for C3, time, and corpus volume.
            X = controls.copy()
            X["C3_predictor"] = x

            model = sm.OLS(y, X).fit(
                cov_type="HAC",
                cov_kwds={
                    "maxlags": HAC_LAGS,
                    "use_correction": True
                }
            )

            # Partial correlation after removing both controls
            # from each series independently.
            x_control = sm.OLS(
                x, controls
            ).fit().resid

            y_control = sm.OLS(
                y, controls
            ).fit().resid

            partial_corr = np.corrcoef(
                x_control, y_control
            )[0, 1]

            results.append({
                "analysis": analysis_name,
                "c3_subcluster": c3,
                "c4_subcluster": c4,
                "months": len(y),
                "partial_correlation": partial_corr,
                "c3_coefficient": model.params["C3_predictor"],
                "hac_standard_error": model.bse["C3_predictor"],
                "hac_p_value": model.pvalues["C3_predictor"],
                "r_squared": model.rsquared
            })

    results = pd.DataFrame(results)

    results["holm_adjusted_p"] = multipletests(
        results["hac_p_value"],
        method="holm"
    )[1]

    results["significant_after_holm"] = (
        results["holm_adjusted_p"] < 0.05
    )

    return results


# ---------------------------------------------------------
# RUN TWO ANALYSES
# ---------------------------------------------------------

# A. Absolute monthly counts, controlling for total corpus volume.
count_data = np.log1p(data[C3 + C4])

count_results = run_controlled_analysis(
    count_data,
    "Log counts controlling for total corpus volume"
)

# B. Shares of the entire monthly corpus.
share_results = run_controlled_analysis(
    corpus_shares,
    "Subcluster shares of entire corpus"
)


# ---------------------------------------------------------
# SAVE OUTPUTS
# ---------------------------------------------------------

all_results = pd.concat(
    [count_results, share_results],
    ignore_index=True
)

all_results.to_csv(
    OUTPUT_DIR / "c3_c4_corpus_volume_adjusted_results.csv",
    index=False
)

data.to_csv(
    OUTPUT_DIR / "c3_c4_monthly_counts_with_total_volume.csv",
    index_label="month"
)

corpus_shares.to_csv(
    OUTPUT_DIR / "c3_c4_monthly_whole_corpus_shares.csv",
    index_label="month"
)


# ---------------------------------------------------------
# DISPLAY
# ---------------------------------------------------------

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

for name in all_results["analysis"].unique():

    print("\n" + "=" * 70)
    print(name.upper())
    print("=" * 70)

    subset = all_results[
        all_results["analysis"] == name
    ]

    print(
        subset[
            [
                "c3_subcluster",
                "c4_subcluster",
                "months",
                "partial_correlation",
                "c3_coefficient",
                "hac_standard_error",
                "hac_p_value",
                "holm_adjusted_p",
                "significant_after_holm",
                "r_squared"
            ]
        ].round(4).to_string(index=False)
    )


print("\n" + "=" * 70)
print("FILES SAVED")
print("=" * 70)

print(OUTPUT_DIR / "c3_c4_corpus_volume_adjusted_results.csv")
print(OUTPUT_DIR / "c3_c4_monthly_counts_with_total_volume.csv")
print(OUTPUT_DIR / "c3_c4_monthly_whole_corpus_shares.csv")

print("\nAll relationships are exploratory.")
print("Controlling for corpus volume does not establish causation.")
