
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"

C4_DIR = (
    DATA_DIR
    / "full_corpus_inspection"
    / "c4_secondary_clustering"
)

OUTPUT_DIR = C4_DIR / "timeline"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("Loading C4 subcluster assignments...")

df = pd.read_csv(
    C4_DIR / "c4_subclustered_articles.csv"
)

df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce"
)

df = df.dropna(subset=["date"]).copy()

df["month"] = df["date"].dt.to_period("M").astype(str)

df["year"] = df["date"].dt.year

print(f"Articles loaded: {len(df):,}")


# --------------------------------------------------
# 3. MONTHLY ARTICLE COUNTS
# --------------------------------------------------

print("\nCalculating monthly article counts...")

monthly_counts = (
    df.groupby(["month", "subcluster"])
    .size()
    .unstack(fill_value=0)
    .sort_index()
)

monthly_counts.to_csv(
    OUTPUT_DIR / "c4_monthly_subcluster_counts.csv"
)


# --------------------------------------------------
# 4. MONTHLY SHARES
# --------------------------------------------------

monthly_shares = monthly_counts.div(
    monthly_counts.sum(axis=1),
    axis=0
)

monthly_shares.to_csv(
    OUTPUT_DIR / "c4_monthly_subcluster_shares.csv"
)


# --------------------------------------------------
# 5. THREE-MONTH ROLLING SHARES
# --------------------------------------------------

rolling_shares = monthly_shares.rolling(
    window=3,
    min_periods=3
).mean()

rolling_shares.to_csv(
    OUTPUT_DIR / "c4_three_month_rolling_shares.csv"
)


# --------------------------------------------------
# 6. YEARLY COUNTS AND SHARES
# --------------------------------------------------

yearly_counts = (
    df.groupby(["year", "subcluster"])
    .size()
    .unstack(fill_value=0)
    .sort_index()
)

yearly_counts.to_csv(
    OUTPUT_DIR / "c4_yearly_subcluster_counts.csv"
)

yearly_shares = yearly_counts.div(
    yearly_counts.sum(axis=1),
    axis=0
)

yearly_shares.to_csv(
    OUTPUT_DIR / "c4_yearly_subcluster_shares.csv"
)


# --------------------------------------------------
# 7. PEAK PERIODS
# --------------------------------------------------

peak_results = []

for cluster_id in sorted(df["subcluster"].unique()):

    monthly_peak = monthly_shares[cluster_id].idxmax()

    rolling_peak = rolling_shares[cluster_id].idxmax()

    peak_results.append({
        "subcluster": cluster_id,
        "monthly_peak": monthly_peak,
        "monthly_peak_share": monthly_shares.loc[
            monthly_peak, cluster_id
        ],
        "monthly_peak_count": monthly_counts.loc[
            monthly_peak, cluster_id
        ],
        "rolling_peak": rolling_peak,
        "rolling_peak_share": rolling_shares.loc[
            rolling_peak, cluster_id
        ]
    })

peaks = pd.DataFrame(peak_results)

peaks.to_csv(
    OUTPUT_DIR / "c4_subcluster_peak_periods.csv",
    index=False
)


# --------------------------------------------------
# 8. TIMELINE VISUALIZATION
# --------------------------------------------------

print("\nCreating timeline visualization...")

fig, ax = plt.subplots(figsize=(15, 7))

for cluster_id in sorted(monthly_shares.columns):

    ax.plot(
        monthly_shares.index,
        monthly_shares[cluster_id],
        label=f"C4.{cluster_id}",
        linewidth=1.5,
        alpha=0.35
    )

    ax.plot(
        rolling_shares.index,
        rolling_shares[cluster_id],
        linewidth=2.5,
        label=f"C4.{cluster_id} (3-month average)"
    )

ax.set_title(
    "C4 Secondary Cluster Activity Over Time",
    fontsize=14
)

ax.set_xlabel("Month")
ax.set_ylabel("Share of monthly C4 articles")

ax.legend()
ax.grid(alpha=0.25)

plt.xticks(
    range(0, len(monthly_shares.index), 3),
    monthly_shares.index[::3],
    rotation=45
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "c4_subcluster_timeline.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 9. PRINT RESULTS
# --------------------------------------------------

print("\n" + "=" * 65)
print("C4 TEMPORAL ANALYSIS")
print("=" * 65)

print("\nYEARLY ARTICLE COUNTS")

print(yearly_counts)

print("\nYEARLY ARTICLE SHARES")

print(yearly_shares.round(3))

print("\nSUBCLUSTER PEAK PERIODS")

print(peaks.to_string(index=False))

print("\nLATEST 12 MONTHLY SHARES")

print(monthly_shares.tail(12).round(3))

print("\nFiles saved to:")
print(OUTPUT_DIR)

print("\nC4 TEMPORAL ANALYSIS COMPLETE")
