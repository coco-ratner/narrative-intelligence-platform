
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


# ---------------------------------------------------------
# PATHS AND SETTINGS
# ---------------------------------------------------------

BASE_DIR = Path(
    "data/processed/full_corpus_inspection/c3_c4_comparison"
)

COUNTS_FILE = (
    BASE_DIR / "temporal" / "c3_c4_monthly_article_counts.csv"
)

SHARES_FILE = (
    BASE_DIR / "temporal" / "c3_c4_monthly_subcluster_shares.csv"
)

OUTPUT_DIR = BASE_DIR / "temporal_validation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HAC_LAGS = 3

C3_CLUSTERS = ["C3.0", "C3.1", "C3.2"]
C4_CLUSTERS = ["C4.0", "C4.1", "C4.2"]


# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------

def load_monthly_data(filepath):
    df = pd.read_csv(filepath)

    possible_month_columns = [
        "month", "Month", "date", "Date", "Unnamed: 0"
    ]

    month_column = next(
        (col for col in possible_month_columns if col in df.columns),
        None
    )

    if month_column is not None:
        df = df.set_index(month_column)

    df.index = pd.to_datetime(
        df.index.astype(str),
        errors="coerce"
    )

    df = df.loc[~df.index.isna()].copy()
    df.columns = df.columns.astype(str).str.strip()

    expected = C3_CLUSTERS + C4_CLUSTERS

    missing = [col for col in expected if col not in df.columns]

    if missing:
        raise ValueError(
            f"Missing columns in {filepath}: {missing}"
        )

    df = df[expected].apply(pd.to_numeric, errors="coerce")
    return df.sort_index()


counts = load_monthly_data(COUNTS_FILE)
shares = load_monthly_data(SHARES_FILE)

common_months = counts.index.intersection(shares.index)

counts = counts.loc[common_months]
shares = shares.loc[common_months]

# Log transformation reduces the influence of very high-count months.
log_counts = np.log1p(counts)

print("=" * 70)
print("C3 / C4 TREND-ADJUSTED TEMPORAL VALIDATION")
print("=" * 70)

print(f"\nMonths analyzed: {len(common_months)}")
print(
    f"Date range: {common_months.min().date()} "
    f"to {common_months.max().date()}"
)
print(f"HAC maximum lags: {HAC_LAGS}")


# ---------------------------------------------------------
# REMOVE LINEAR TIME TRENDS
# ---------------------------------------------------------

def remove_linear_trend(series, time_index):
    """
    Regress a series on a constant and linear time trend.
    Return the residuals.
    """
    X = sm.add_constant(time_index)

    model = sm.OLS(series, X).fit()

    return model.resid


def holm_adjust(p_values):
    return multipletests(
        p_values,
        method="holm"
    )[1]


# ---------------------------------------------------------
# ANALYZE EACH C3 / C4 PAIR
# ---------------------------------------------------------

def analyze_dataset(data, analysis_name):

    results = []

    time_index = np.arange(len(data), dtype=float)

    for c3 in C3_CLUSTERS:
        for c4 in C4_CLUSTERS:

            pair = data[[c3, c4]].dropna()

            # Rebuild the time index if any observations are missing.
            pair_time = np.arange(len(data), dtype=float)[
                data[[c3, c4]].notna().all(axis=1).values
            ]

            if len(pair) < 10:
                continue

            x = pair[c3].to_numpy(dtype=float)
            y = pair[c4].to_numpy(dtype=float)

            # Remove linear trends from both series.
            x_resid = remove_linear_trend(x, pair_time)
            y_resid = remove_linear_trend(y, pair_time)

            detrended_correlation = np.corrcoef(
                x_resid, y_resid
            )[0, 1]

            # Regression: C4 outcome explained by C3 and time.
            X = pd.DataFrame({
                "time_trend": pair_time,
                "C3_subcluster": x
            })

            X = sm.add_constant(X)

            model = sm.OLS(y, X).fit(
                cov_type="HAC",
                cov_kwds={
                    "maxlags": HAC_LAGS,
                    "use_correction": True
                }
            )

            results.append({
                "analysis": analysis_name,
                "c3_subcluster": c3,
                "c4_subcluster": c4,
                "months_compared": len(pair),
                "detrended_correlation": detrended_correlation,
                "c3_regression_coefficient": (
                    model.params["C3_subcluster"]
                ),
                "c3_hac_standard_error": (
                    model.bse["C3_subcluster"]
                ),
                "c3_hac_p_value": (
                    model.pvalues["C3_subcluster"]
                ),
                "time_trend_coefficient": (
                    model.params["time_trend"]
                ),
                "time_trend_hac_p_value": (
                    model.pvalues["time_trend"]
                ),
                "r_squared": model.rsquared
            })

    results = pd.DataFrame(results)

    if not results.empty:
        results["c3_hac_holm_p"] = holm_adjust(
            results["c3_hac_p_value"]
        )

        results["significant_after_holm"] = (
            results["c3_hac_holm_p"] < 0.05
        )

    return results


# ---------------------------------------------------------
# RUN SHARE AND COUNT ANALYSES
# ---------------------------------------------------------

share_results = analyze_dataset(
    shares,
    "Monthly share levels"
)

count_results = analyze_dataset(
    log_counts,
    "Log-transformed monthly counts"
)

all_results = pd.concat(
    [share_results, count_results],
    ignore_index=True
)


# ---------------------------------------------------------
# SAVE RESULTS
# ---------------------------------------------------------

output_file = (
    OUTPUT_DIR / "c3_c4_trend_adjusted_results.csv"
)

all_results.to_csv(output_file, index=False)

share_results.to_csv(
    OUTPUT_DIR / "c3_c4_trend_adjusted_shares.csv",
    index=False
)

count_results.to_csv(
    OUTPUT_DIR / "c3_c4_trend_adjusted_log_counts.csv",
    index=False
)


# ---------------------------------------------------------
# DISPLAY RESULTS
# ---------------------------------------------------------

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 35)

for analysis_name in all_results["analysis"].unique():

    subset = all_results[
        all_results["analysis"] == analysis_name
    ]

    print("\n" + "=" * 70)
    print(analysis_name.upper())
    print("=" * 70)

    columns = [
        "c3_subcluster",
        "c4_subcluster",
        "months_compared",
        "detrended_correlation",
        "c3_regression_coefficient",
        "c3_hac_standard_error",
        "c3_hac_p_value",
        "c3_hac_holm_p",
        "significant_after_holm",
        "r_squared"
    ]

    print(
        subset[columns].round(4).to_string(index=False)
    )


print("\n" + "=" * 70)
print("FILES SAVED")
print("=" * 70)

print(output_file)
print(OUTPUT_DIR / "c3_c4_trend_adjusted_shares.csv")
print(OUTPUT_DIR / "c3_c4_trend_adjusted_log_counts.csv")

print("\nINTERPRETATION NOTES:")
print(
    "Detrended correlation measures the relationship after "
    "removing a linear time trend from both series."
)
print(
    "Regression coefficients test the C3/C4 association while "
    "controlling for a linear time trend."
)
print(
    "HAC standard errors use three monthly lags to account for "
    "some heteroskedasticity and autocorrelation."
)
print(
    "Holm correction is applied separately to the nine comparisons "
    "within each analysis."
)
print(
    "These procedures do not establish causation and do not "
    "eliminate every possible time-series limitation."
)
