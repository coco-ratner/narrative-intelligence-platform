
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data", "processed")

METADATA_FILE = os.path.join(
    DATA_DIR, "full_corpus_embedding_metadata.csv"
)

CLUSTERED_FILE = os.path.join(
    DATA_DIR, "full_corpus_clustered_articles.csv"
)

TIMELINE_FILE = os.path.join(
    DATA_DIR,
    "full_corpus_inspection",
    "timeline_analysis",
    "monthly_cluster_timeline.csv"
)

OUTPUT_DIR = os.path.join(
    DATA_DIR,
    "full_corpus_inspection",
    "temporal_investigation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("\nLoading article and timeline data...")

metadata = pd.read_csv(METADATA_FILE)
clustered = pd.read_csv(CLUSTERED_FILE)
timeline = pd.read_csv(TIMELINE_FILE)

if not metadata["link"].equals(clustered["link"]):
    raise ValueError("Metadata and cluster row order do not match.")

df = metadata.copy()
df["cluster"] = clustered["cluster"].astype(int)
df["date"] = pd.to_datetime(df["date"])

# --------------------------------------------------
# CORRECTED THREE-MONTH PEAK ANALYSIS
# --------------------------------------------------

share_columns = [
    f"cluster_{i}_share"
    for i in range(8)
]

rolling_columns = [
    f"cluster_{i}_rolling_3m"
    for i in range(8)
]

peak_results = []

for cluster in range(8):

    share_col = f"cluster_{cluster}_share"
    rolling_col = f"cluster_{cluster}_rolling_3m"

    monthly_peak_idx = timeline[share_col].idxmax()
    sustained_peak_idx = timeline[rolling_col].idxmax()

    peak_results.append({
        "cluster": cluster,
        "monthly_peak": timeline.loc[
            monthly_peak_idx, "date"
        ],
        "monthly_peak_share": timeline.loc[
            monthly_peak_idx, share_col
        ],
        "sustained_peak": timeline.loc[
            sustained_peak_idx, "date"
        ],
        "highest_3month_average": timeline.loc[
            sustained_peak_idx, rolling_col
        ]
    })

peaks = pd.DataFrame(peak_results)

peaks.to_csv(
    os.path.join(OUTPUT_DIR, "corrected_peak_analysis.csv"),
    index=False
)

print("\nCORRECTED PEAK ANALYSIS")
print(peaks.round(4).to_string(index=False))


# --------------------------------------------------
# EXTRACT ARTICLES AROUND KEY PERIODS
# --------------------------------------------------

periods = [
    {
        "name": "C5_March_2022",
        "cluster": 5,
        "start": "2022-03-01",
        "end": "2022-03-31"
    },
    {
        "name": "C2_February_2025",
        "cluster": 2,
        "start": "2025-02-01",
        "end": "2025-02-28"
    },
    {
        "name": "C3_March_2025",
        "cluster": 3,
        "start": "2025-03-01",
        "end": "2025-03-31"
    }
]

results = []

for period in periods:

    subset = df[
        (df["cluster"] == period["cluster"]) &
        (df["date"] >= period["start"]) &
        (df["date"] <= period["end"])
    ].copy()

    subset = subset.sort_values("date")

    print("\n" + "=" * 65)
    print(period["name"])
    print("Articles:", len(subset))
    print("=" * 65)

    # Sample 30 articles across the month.
    if len(subset) > 30:
        sample = subset.sample(
            n=30,
            random_state=42
        ).sort_values("date")
    else:
        sample = subset

    for _, article in sample.iterrows():

        results.append({
            "period": period["name"],
            "cluster": period["cluster"],
            "date": article["date"].strftime("%Y-%m-%d"),
            "title": article["title_original"],
            "category": article["category"],
            "link": article["link"]
        })

        print(
            article["date"].strftime("%Y-%m-%d"),
            "|",
            article["title_original"]
        )


# Save extracted article sample.
articles = pd.DataFrame(results)

articles.to_csv(
    os.path.join(OUTPUT_DIR, "peak_period_article_samples.csv"),
    index=False
)

print("\n" + "=" * 65)
print("TEMPORAL INVESTIGATION COMPLETE")
print("=" * 65)

print("\nOutput folder:")
print(OUTPUT_DIR)

print("\nFiles created:")
print("- corrected_peak_analysis.csv")
print("- peak_period_article_samples.csv")
