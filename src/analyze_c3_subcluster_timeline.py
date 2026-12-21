from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "full_corpus_inspection"
    / "c3_secondary_clustering"
    / "c3_subclustered_articles.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "full_corpus_inspection"
    / "c3_secondary_clustering"
    / "timeline"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading C3 secondary clustering results...")

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(df["date"], errors="coerce")

df = df.dropna(subset=["date", "subcluster"]).copy()

df["month"] = df["date"].dt.to_period("M")
df["year"] = df["date"].dt.year

print(f"Articles loaded: {len(df):,}")
print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")


# ============================================================
# MONTHLY ARTICLE COUNTS
# ============================================================

monthly_counts = (
    df.groupby(["month", "subcluster"])
    .size()
    .unstack(fill_value=0)
    .sort_index()
)

monthly_counts.index = monthly_counts.index.astype(str)

monthly_counts.to_csv(
    OUTPUT_DIR / "c3_monthly_subcluster_counts.csv"
)


# ============================================================
# MONTHLY SHARES
# ============================================================

monthly_shares = monthly_counts.div(
    monthly_counts.sum(axis=1),
    axis=0
)

monthly_shares.to_csv(
    OUTPUT_DIR / "c3_monthly_subcluster_shares.csv"
)


# ============================================================
# THREE-MONTH ROLLING AVERAGES
# ============================================================

rolling_shares = monthly_shares.rolling(
    window=3,
    min_periods=3
).mean()

rolling_shares.to_csv(
    OUTPUT_DIR / "c3_three_month_rolling_shares.csv"
)


# ============================================================
# YEARLY DISTRIBUTION
# ============================================================

yearly_counts = (
    df.groupby(["year", "subcluster"])
    .size()
    .unstack(fill_value=0)
    .sort_index()
)

yearly_shares = yearly_counts.div(
    yearly_counts.sum(axis=1),
    axis=0
)

yearly_counts.to_csv(
    OUTPUT_DIR / "c3_yearly_subcluster_counts.csv"
)

yearly_shares.to_csv(
    OUTPUT_DIR / "c3_yearly_subcluster_shares.csv"
)


# ============================================================
# IDENTIFY MONTHLY PEAKS
# ============================================================

peak_rows = []

for subcluster in monthly_shares.columns:

    monthly_peak_month = monthly_shares[subcluster].idxmax()
    monthly_peak_share = monthly_shares.loc[
        monthly_peak_month, subcluster
    ]

    valid_rolling = rolling_shares[subcluster].dropna()

    rolling_peak_month = valid_rolling.idxmax()
    rolling_peak_share = valid_rolling.max()

    peak_rows.append({
        "subcluster": subcluster,
        "monthly_peak_month": monthly_peak_month,
        "monthly_peak_share": monthly_peak_share,
        "rolling_peak_month": rolling_peak_month,
        "rolling_3_month_average": rolling_peak_share
    })

peaks = pd.DataFrame(peak_rows)

peaks.to_csv(
    OUTPUT_DIR / "c3_subcluster_peak_periods.csv",
    index=False
)


# ============================================================
# PLOT MONTHLY SHARE TRENDS
# ============================================================

plt.figure(figsize=(14, 7))

for subcluster in monthly_shares.columns:

    plt.plot(
        monthly_shares.index,
        monthly_shares[subcluster],
        alpha=0.35,
        label=f"C3.{subcluster} monthly"
    )

    plt.plot(
        rolling_shares.index,
        rolling_shares[subcluster],
        linewidth=2,
        label=f"C3.{subcluster} 3-month average"
    )

plt.title("C3 Secondary Clusters: Monthly Share of C3 Articles")
plt.xlabel("Month")
plt.ylabel("Share of monthly C3 articles")
plt.xticks(rotation=90)
plt.legend(ncol=2)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "c3_subcluster_timeline.png",
    dpi=300
)

plt.close()


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n" + "=" * 60)
print("C3 TEMPORAL ANALYSIS")
print("=" * 60)

print("\nYEARLY ARTICLE COUNTS")
print(yearly_counts.to_string())

print("\nYEARLY SHARES")
print(yearly_shares.round(3).to_string())

print("\nPEAK PERIODS")
print(peaks.to_string(index=False))

print("\nMONTHLY SHARES — LATEST 12 MONTHS")
print(monthly_shares.tail(12).round(3).to_string())

print(f"\nOutputs saved to:\n{OUTPUT_DIR}")
