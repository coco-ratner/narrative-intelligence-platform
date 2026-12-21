
from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer


BASE_DIR = Path("data/processed")

INPUT_FILE = (
    BASE_DIR
    / "full_corpus_inspection"
    / "c5_secondary_clustering"
    / "c5_subclustered_articles.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "full_corpus_inspection"
    / "c5_secondary_clustering"
    / "inspection"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SAMPLE_SIZE = 30


# ---------------------------------------------------------
# LOAD ARTICLES
# ---------------------------------------------------------

print("Loading C5 secondary-cluster assignments...")

df = pd.read_csv(INPUT_FILE)

print(f"Articles loaded: {len(df):,}")


# ---------------------------------------------------------
# REPRESENTATIVE HEADLINES
# ---------------------------------------------------------

print("\nSelecting representative headlines...")

representatives = []

for subcluster in sorted(df["subcluster"].unique()):

    subset = df[
        df["subcluster"] == subcluster
    ].copy()

    sample = subset.sample(
        n=min(SAMPLE_SIZE, len(subset)),
        random_state=RANDOM_STATE
    )

    for _, row in sample.iterrows():

        representatives.append({
            "subcluster": subcluster,
            "date": row["date"],
            "headline": row["title_original"],
            "category": row["category"],
            "link": row["link"]
        })

representatives_df = pd.DataFrame(representatives)

representatives_df.to_csv(
    OUTPUT_DIR / "c5_representative_articles.csv",
    index=False
)


# ---------------------------------------------------------
# KEYWORD EXTRACTION
# ---------------------------------------------------------

print("\nExtracting subcluster keywords...")

vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    min_df=3,
    max_df=0.80,
    stop_words=None,
    token_pattern=r"(?u)\b[^\W\d_][^\W\d_]+\b"
)

# Headlines provide a consistent, compact input for initial
# keyword inspection. This is exploratory, not a full-text
# topic model.
tfidf = vectorizer.fit_transform(
    df["title_original"].fillna("")
)

terms = np.array(vectorizer.get_feature_names_out())

keyword_results = []

for subcluster in sorted(df["subcluster"].unique()):

    indices = np.where(
        df["subcluster"].to_numpy() == subcluster
    )[0]

    mean_scores = np.asarray(
        tfidf[indices].mean(axis=0)
    ).ravel()

    top_indices = mean_scores.argsort()[::-1][:30]

    for rank, index in enumerate(top_indices, start=1):

        keyword_results.append({
            "subcluster": subcluster,
            "rank": rank,
            "keyword": terms[index],
            "score": mean_scores[index]
        })

keywords_df = pd.DataFrame(keyword_results)

keywords_df.to_csv(
    OUTPUT_DIR / "c5_subcluster_keywords.csv",
    index=False
)


# ---------------------------------------------------------
# CATEGORY DISTRIBUTION
# ---------------------------------------------------------

category_distribution = (
    df.groupby(["subcluster", "category"])
    .size()
    .reset_index(name="article_count")
)

category_distribution["percentage"] = (
    category_distribution["article_count"]
    /
    category_distribution.groupby(
        "subcluster"
    )["article_count"].transform("sum")
    * 100
)

category_distribution.to_csv(
    OUTPUT_DIR / "c5_category_distribution.csv",
    index=False
)


# ---------------------------------------------------------
# MONTHLY ACTIVITY
# ---------------------------------------------------------

df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce"
)

df["month"] = df["date"].dt.to_period("M").astype(str)

monthly = (
    df.groupby(["month", "subcluster"])
    .size()
    .reset_index(name="article_count")
)

monthly.to_csv(
    OUTPUT_DIR / "c5_monthly_activity.csv",
    index=False
)


# ---------------------------------------------------------
# PRINT RESULTS
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("C5 REPRESENTATIVE HEADLINES")
print("=" * 70)

for subcluster in sorted(df["subcluster"].unique()):

    print(f"\n\n{'#' * 70}")
    print(f"SUBCLUSTER C5.{subcluster}")
    print(f"{'#' * 70}")

    subset = representatives_df[
        representatives_df["subcluster"] == subcluster
    ]

    for _, row in subset.iterrows():

        print(
            f"\nDate: {row['date']}"
            f"\nCategory: {row['category']}"
            f"\nHeadline: {row['headline']}"
        )


print("\n\n" + "=" * 70)
print("TOP KEYWORDS")
print("=" * 70)

for subcluster in sorted(df["subcluster"].unique()):

    subset = keywords_df[
        keywords_df["subcluster"] == subcluster
    ].head(20)

    print(f"\nC5.{subcluster}")

    print(
        ", ".join(subset["keyword"].tolist())
    )


print("\n\n" + "=" * 70)
print("OUTPUT FILES")
print("=" * 70)

print(OUTPUT_DIR)
print("c5_representative_articles.csv")
print("c5_subcluster_keywords.csv")
print("c5_category_distribution.csv")
print("c5_monthly_activity.csv")
