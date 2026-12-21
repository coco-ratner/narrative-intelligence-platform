
import pandas as pd
import numpy as np

from pathlib import Path


# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"

C4_DIR = (
    DATA_DIR
    / "full_corpus_inspection"
    / "c4_secondary_clustering"
)

OUTPUT_DIR = C4_DIR / "temporal_investigation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SAMPLE_SIZE = 30
PRINT_SIZE = 10


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("Loading C4 articles and full article text...")

clusters = pd.read_csv(
    C4_DIR / "c4_subclustered_articles.csv"
)

full_articles = pd.read_csv(
    DATA_DIR / "preprocessed_articles.csv",
    usecols=["link", "analysis_text"]
)

df = clusters.merge(
    full_articles,
    on="link",
    how="left",
    validate="one_to_one"
)

if df["analysis_text"].isna().any():
    print(
        "WARNING: Some articles could not be matched "
        "to full text."
    )

df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce"
)

df["month"] = df["date"].dt.to_period("M").astype(str)

print(f"Articles matched: {df['analysis_text'].notna().sum():,}")


# --------------------------------------------------
# 3. DEFINE INVESTIGATION PERIODS
# --------------------------------------------------

periods = [
    {
        "name": "C4.0_May_2022",
        "subcluster": 0,
        "start": "2022-05",
        "end": "2022-05"
    },
    {
        "name": "C4.1_June_2023",
        "subcluster": 1,
        "start": "2023-06",
        "end": "2023-06"
    },
    {
        "name": "C4.2_December_2024",
        "subcluster": 2,
        "start": "2024-12",
        "end": "2024-12"
    },
    {
        "name": "C4.2_January_February_2025",
        "subcluster": 2,
        "start": "2025-01",
        "end": "2025-02"
    }
]


# --------------------------------------------------
# 4. SAMPLE ARTICLES
# --------------------------------------------------

rng = np.random.default_rng(RANDOM_STATE)

sampled_groups = []

print("\nSampling articles from peak periods...")

for period in periods:

    subset = df[
        (df["subcluster"] == period["subcluster"])
        & (df["month"] >= period["start"])
        & (df["month"] <= period["end"])
    ].copy()

    subset = subset.dropna(
        subset=["analysis_text", "title_original"]
    )

    sample_count = min(
        SAMPLE_SIZE,
        len(subset)
    )

    if sample_count == 0:
        print(f"No articles found for {period['name']}")
        continue

    selected_indices = rng.choice(
        subset.index.to_numpy(),
        size=sample_count,
        replace=False
    )

    sample = subset.loc[selected_indices].copy()

    sample["investigation_period"] = period["name"]

    sample = sample.sort_values("date")

    sampled_groups.append(sample)

    print(
        f"{period['name']}: "
        f"{len(subset):,} available, "
        f"{len(sample)} sampled"
    )


# --------------------------------------------------
# 5. SAVE FULL SAMPLE
# --------------------------------------------------

sampled = pd.concat(
    sampled_groups,
    ignore_index=True
)

sampled.to_csv(
    OUTPUT_DIR / "c4_peak_period_article_samples.csv",
    index=False
)


# --------------------------------------------------
# 6. PRINT FULL-TEXT EXCERPTS
# --------------------------------------------------

print("\n" + "=" * 75)
print("C4 TEMPORAL PEAK ARTICLE INSPECTION")
print("=" * 75)

for period_name in sampled["investigation_period"].unique():

    group = sampled[
        sampled["investigation_period"] == period_name
    ]

    print("\n" + "#" * 75)
    print(period_name)
    print("#" * 75)

    print(f"\nArticles sampled: {len(group)}")

    # Print up to 10 articles from each period.
    for _, article in group.head(PRINT_SIZE).iterrows():

        print("\n" + "-" * 75)

        print(f"Date: {article['date'].date()}")

        print(f"Headline: {article['title_original']}")

        print("\nArticle excerpt:\n")

        print(
            str(article["analysis_text"])[:900]
        )

        if len(str(article["analysis_text"])) > 900:
            print("\n[Excerpt truncated]")


# --------------------------------------------------
# 7. FINAL OUTPUT
# --------------------------------------------------

print("\n" + "=" * 75)
print("C4 TEMPORAL INVESTIGATION COMPLETE")
print("=" * 75)

print(f"\nArticles sampled: {len(sampled)}")

print(
    "\nFull sample saved to:\n"
    f"{OUTPUT_DIR / 'c4_peak_period_article_samples.csv'}"
)
