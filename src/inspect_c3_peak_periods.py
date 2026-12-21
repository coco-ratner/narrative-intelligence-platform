from pathlib import Path

import pandas as pd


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
    / "temporal_investigation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_SIZE = 30
RANDOM_STATE = 42

# Three-month investigation windows.
PERIODS = {
    0: ("2022-03-01", "2022-05-31"),
    1: ("2025-01-01", "2025-03-31"),
    2: ("2023-10-01", "2023-12-31"),
}

SUBCLUSTER_LABELS = {
    0: "US-China competition and technology",
    1: "US politics and Ukraine policy",
    2: "Middle East security and US military involvement",
}


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading C3 articles...")

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(df["date"], errors="coerce")
df = df.dropna(subset=["date", "subcluster"]).copy()

df["subcluster"] = df["subcluster"].astype(int)

print(f"Articles loaded: {len(df):,}")


# ============================================================
# EXTRACT RANDOM SAMPLES
# ============================================================

all_samples = []
period_summary = []

for subcluster, (start_date, end_date) in PERIODS.items():

    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)

    period_articles = df[
        (df["subcluster"] == subcluster)
        & (df["date"] >= start)
        & (df["date"] <= end)
    ].copy()

    sample_count = min(SAMPLE_SIZE, len(period_articles))

    sample = period_articles.sample(
        n=sample_count,
        random_state=RANDOM_STATE
    ).copy()

    sample["investigation_period"] = (
        f"{start_date} to {end_date}"
    )

    sample["subcluster_label"] = SUBCLUSTER_LABELS[subcluster]

    sample = sample.sort_values("date")

    all_samples.append(sample)

    period_summary.append({
        "subcluster": subcluster,
        "subcluster_label": SUBCLUSTER_LABELS[subcluster],
        "period": f"{start_date} to {end_date}",
        "total_articles_in_period": len(period_articles),
        "articles_sampled": sample_count
    })

    print("\n" + "=" * 65)
    print(f"SUBCLUSTER {subcluster}: {SUBCLUSTER_LABELS[subcluster]}")
    print(f"Period: {start_date} to {end_date}")
    print(f"Articles available: {len(period_articles):,}")
    print(f"Articles sampled: {sample_count}")
    print("=" * 65)

    for _, row in sample.iterrows():
        print(
            f"\n{row['date'].date()} | "
            f"{row['title_original']}"
        )


# ============================================================
# SAVE RESULTS
# ============================================================

samples_df = pd.concat(all_samples, ignore_index=True)

columns_to_save = [
    "subcluster",
    "subcluster_label",
    "investigation_period",
    "date",
    "title_original",
    "category",
    "link"
]

samples_df[columns_to_save].to_csv(
    OUTPUT_DIR / "c3_peak_period_article_samples.csv",
    index=False
)

summary_df = pd.DataFrame(period_summary)

summary_df.to_csv(
    OUTPUT_DIR / "c3_peak_period_summary.csv",
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("PEAK PERIOD INSPECTION COMPLETE")
print("=" * 65)

print(summary_df.to_string(index=False))

print("\nTotal articles sampled:", len(samples_df))

print(f"\nFiles saved to:\n{OUTPUT_DIR}")
