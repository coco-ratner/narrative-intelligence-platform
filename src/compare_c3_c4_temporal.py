
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr, pearsonr

BASE = Path("data/processed/full_corpus_inspection")

C3_FILE = BASE / "c3_secondary_clustering" / "c3_subclustered_articles.csv"
C4_FILE = BASE / "c4_secondary_clustering" / "c4_subclustered_articles.csv"

OUTPUT = BASE / "c3_c4_comparison" / "temporal"
OUTPUT.mkdir(parents=True, exist_ok=True)

print("Loading C3 and C4 assignments...")

c3 = pd.read_csv(C3_FILE)
c4 = pd.read_csv(C4_FILE)

c3["date"] = pd.to_datetime(c3["date"])
c4["date"] = pd.to_datetime(c4["date"])

c3["month"] = c3["date"].dt.to_period("M").astype(str)
c4["month"] = c4["date"].dt.to_period("M").astype(str)

# --------------------------------------------------
# MONTHLY COUNTS
# --------------------------------------------------

c3_counts = (
    c3.groupby(["month", "subcluster"])
    .size()
    .unstack(fill_value=0)
)

c4_counts = (
    c4.groupby(["month", "subcluster"])
    .size()
    .unstack(fill_value=0)
)

c3_counts.columns = [f"C3.{x}" for x in c3_counts.columns]
c4_counts.columns = [f"C4.{x}" for x in c4_counts.columns]

monthly_counts = c3_counts.join(c4_counts, how="outer").fillna(0)

monthly_counts.index = pd.PeriodIndex(
    monthly_counts.index,
    freq="M"
)

full_months = pd.period_range(
    monthly_counts.index.min(),
    monthly_counts.index.max(),
    freq="M"
)

monthly_counts = monthly_counts.reindex(
    full_months,
    fill_value=0
)

monthly_counts.index.name = "month"

monthly_counts.to_csv(
    OUTPUT / "c3_c4_monthly_article_counts.csv"
)

# --------------------------------------------------
# MONTHLY SHARES WITHIN EACH PRIMARY CLUSTER
# --------------------------------------------------

c3_columns = [x for x in monthly_counts.columns if x.startswith("C3.")]
c4_columns = [x for x in monthly_counts.columns if x.startswith("C4.")]

c3_totals = monthly_counts[c3_columns].sum(axis=1)
c4_totals = monthly_counts[c4_columns].sum(axis=1)

c3_shares = monthly_counts[c3_columns].div(
    c3_totals.replace(0, np.nan), axis=0
)

c4_shares = monthly_counts[c4_columns].div(
    c4_totals.replace(0, np.nan), axis=0
)

monthly_shares = pd.concat(
    [c3_shares, c4_shares],
    axis=1
)

monthly_shares.to_csv(
    OUTPUT / "c3_c4_monthly_subcluster_shares.csv"
)

# --------------------------------------------------
# THREE-MONTH ROLLING SHARES
# --------------------------------------------------

rolling_shares = monthly_shares.rolling(
    window=3,
    min_periods=3
).mean()

rolling_shares.to_csv(
    OUTPUT / "c3_c4_three_month_rolling_shares.csv"
)

# --------------------------------------------------
# CORRELATION BETWEEN SUBCLUSTER TIMELINES
# --------------------------------------------------

rows = []

for c3_name in c3_columns:
    for c4_name in c4_columns:

        valid = monthly_shares[
            [c3_name, c4_name]
        ].dropna()

        pearson = pearsonr(
            valid[c3_name],
            valid[c4_name]
        )

        spearman = spearmanr(
            valid[c3_name],
            valid[c4_name]
        )

        rows.append({
            "c3_subcluster": c3_name,
            "c4_subcluster": c4_name,
            "months_compared": len(valid),
            "pearson_correlation": pearson.statistic,
            "pearson_p_value": pearson.pvalue,
            "spearman_correlation": spearman.statistic,
            "spearman_p_value": spearman.pvalue
        })

correlations = pd.DataFrame(rows).sort_values(
    "spearman_correlation",
    ascending=False
)

correlations.to_csv(
    OUTPUT / "c3_c4_temporal_correlations.csv",
    index=False
)

# --------------------------------------------------
# PEAK MONTHS
# --------------------------------------------------

peak_rows = []

for column in monthly_shares.columns:

    peak_month = monthly_shares[column].idxmax()

    peak_rows.append({
        "subcluster": column,
        "peak_month": str(peak_month),
        "peak_share": monthly_shares.loc[peak_month, column],
        "article_count": monthly_counts.loc[peak_month, column]
    })

peaks = pd.DataFrame(peak_rows)

peaks.to_csv(
    OUTPUT / "c3_c4_temporal_peak_months.csv",
    index=False
)

# --------------------------------------------------
# PRINT RESULTS
# --------------------------------------------------

print("\n" + "=" * 75)
print("C3 / C4 TEMPORAL CORRELATIONS")
print("=" * 75)

print(correlations.round(4).to_string(index=False))

print("\n" + "=" * 75)
print("SUBCLUSTER PEAK MONTHS")
print("=" * 75)

print(peaks.round(4).to_string(index=False))

print("\n" + "=" * 75)
print("LATEST 12 MONTHS: WITHIN-CLUSTER SHARES")
print("=" * 75)

print(monthly_shares.tail(12).round(3).to_string())

print("\n" + "=" * 75)
print("FILES SAVED TO")
print("=" * 75)

print(OUTPUT)
