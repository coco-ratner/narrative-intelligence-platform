
import os
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
INSPECTION_DIR = os.path.join(DATA_DIR, "full_corpus_inspection")

INPUT_FILE = os.path.join(
    INSPECTION_DIR,
    "cluster_monthly_activity.csv"
)

OUTPUT_DIR = os.path.join(
    INSPECTION_DIR,
    "timeline_analysis"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("\nLoading monthly cluster activity...")

df = pd.read_csv(INPUT_FILE)

# Create a proper monthly date field.
df["date"] = pd.to_datetime(
    df["year"].astype(str) + "-" +
    df["month"].astype(str) + "-01"
)

# Convert cluster IDs to consistent labels.
df["cluster"] = df["cluster"].astype(int)

# Pivot: one row per month, one column per cluster.
monthly = df.pivot_table(
    index="date",
    columns="cluster",
    values="article_count",
    aggfunc="sum",
    fill_value=0
).sort_index()

# Calculate total articles published each month.
monthly["total_articles"] = monthly.sum(axis=1)

cluster_columns = [
    column for column in monthly.columns
    if column != "total_articles"
]

# Calculate each cluster's share of monthly coverage.
shares = monthly[cluster_columns].div(
    monthly["total_articles"],
    axis=0
)

shares.columns = [
    f"cluster_{column}_share"
    for column in shares.columns
]

# Three-month rolling average of monthly shares.
rolling_shares = shares.rolling(
    window=3,
    min_periods=1
).mean()

rolling_shares.columns = [
    column.replace("_share", "_rolling_3m")
    for column in rolling_shares.columns
]

# Combine outputs.
timeline = pd.concat(
    [monthly, shares, rolling_shares],
    axis=1
)

timeline.to_csv(
    os.path.join(OUTPUT_DIR, "monthly_cluster_timeline.csv")
)

# Calculate each cluster's highest-coverage months.
peak_results = []

for cluster in cluster_columns:

    share_column = f"cluster_{cluster}_share"
    rolling_column = f"cluster_{cluster}_rolling_3m"

    peak_date = shares[share_column].idxmax()

    peak_results.append({
        "cluster": cluster,
        "peak_month": peak_date.strftime("%Y-%m"),
        "peak_month_article_count": int(
            monthly.loc[peak_date, cluster]
        ),
        "peak_month_share": shares.loc[
            peak_date, share_column
        ],
        "peak_3month_average_share": rolling_shares.loc[
            peak_date, rolling_column
        ]
    })

peaks = pd.DataFrame(peak_results)

peaks = peaks.sort_values(
    "peak_month_share",
    ascending=False
)

peaks.to_csv(
    os.path.join(OUTPUT_DIR, "cluster_peak_months.csv"),
    index=False
)

# Create a chart of monthly cluster shares.
plt.figure(figsize=(15, 8))

for cluster in cluster_columns:

    column = f"cluster_{cluster}_rolling_3m"

    plt.plot(
        rolling_shares.index,
        rolling_shares[column],
        label=f"Cluster {cluster}"
    )

plt.title(
    "Three-Month Rolling Share of News Coverage by Cluster"
)

plt.xlabel("Month")
plt.ylabel("Share of Monthly Articles")

plt.legend(
    title="Cluster",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "cluster_timeline.png"),
    dpi=200
)

plt.close()

print("\n" + "=" * 60)
print("CLUSTER TIMELINE ANALYSIS")
print("=" * 60)

print("\nPEAK COVERAGE MONTHS")

print(
    peaks.to_string(
        index=False,
        formatters={
            "peak_month_share": "{:.2%}".format,
            "peak_3month_average_share": "{:.2%}".format
        }
    )
)

print("\nMonthly records:", len(monthly))
print("Clusters analyzed:", len(cluster_columns))

print("\nFiles saved to:")
print(OUTPUT_DIR)

print("\nTimeline analysis complete.")
