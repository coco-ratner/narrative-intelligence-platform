
from pathlib import Path

import pandas as pd

BASE = Path("data/processed")

INPUT = (
    BASE / "full_corpus_inspection"
    / "c5_secondary_clustering"
    / "c5_subclustered_articles.csv"
)

OUTPUT = (
    BASE / "full_corpus_inspection"
    / "c5_secondary_clustering"
    / "timeline"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

print("Loading C5 articles...")

df = pd.read_csv(INPUT)

df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce"
)

df = df.dropna(subset=["date"])

df["month"] = df["date"].dt.to_period("M").astype(str)

# Monthly article counts
monthly_counts = (
    df.groupby(["month", "subcluster"])
    .size()
    .unstack(fill_value=0)
    .sort_index()
)

# Monthly shares within C5
monthly_shares = monthly_counts.div(
    monthly_counts.sum(axis=1),
    axis=0
)

# Three-month rolling averages
rolling_shares = monthly_shares.rolling(
    window=3,
    min_periods=3
).mean()

# Exclude February 2022 because it is a partial month.
valid_shares = monthly_shares.drop(index="2022-02", errors="ignore")
valid_rolling = rolling_shares.dropna()

# Save results
monthly_counts.to_csv(
    OUTPUT / "c5_monthly_counts.csv"
)

monthly_shares.to_csv(
    OUTPUT / "c5_monthly_shares.csv"
)

rolling_shares.to_csv(
    OUTPUT / "c5_three_month_rolling_shares.csv"
)

# --------------------------------------------------
# PEAK MONTHS
# --------------------------------------------------

print("\n" + "=" * 65)
print("MONTHLY SHARE PEAKS")
print("=" * 65)

for cluster in monthly_shares.columns:

    peak_month = valid_shares[cluster].idxmax()
    peak_share = valid_shares[cluster].max()
    peak_count = monthly_counts.loc[
        peak_month, cluster
    ]

    print(
        f"C5.{cluster}: "
        f"{peak_month} | "
        f"Share: {peak_share:.3f} | "
        f"Articles: {peak_count}"
    )

print("\n" + "=" * 65)
print("THREE-MONTH ROLLING SHARE PEAKS")
print("=" * 65)

for cluster in rolling_shares.columns:

    peak_month = valid_rolling[cluster].idxmax()
    peak_share = valid_rolling[cluster].max()

    print(
        f"C5.{cluster}: "
        f"{peak_month} | "
        f"Rolling share: {peak_share:.4f}"
    )

# --------------------------------------------------
# LATEST 12 MONTHS
# --------------------------------------------------

print("\n" + "=" * 65)
print("LATEST 12 MONTHS — MONTHLY SHARES")
print("=" * 65)

print(
    (monthly_shares.tail(12) * 100)
    .round(1)
    .to_string()
)

print("\n" + "=" * 65)
print("LATEST 12 MONTHS — ARTICLE COUNTS")
print("=" * 65)

print(
    monthly_counts.tail(12).to_string()
)

# --------------------------------------------------
# OUTPUT SUMMARY
# --------------------------------------------------

print("\nFiles saved to:", OUTPUT)
print("c5_monthly_counts.csv")
print("c5_monthly_shares.csv")
print("c5_three_month_rolling_shares.csv")
