from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


PROJECT_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_DIR / "data" / "processed"
    / "full_corpus_inspection" / "c3_secondary_clustering"
    / "c3_subclustered_articles.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR / "data" / "processed"
    / "full_corpus_inspection" / "c3_secondary_clustering"
    / "c3_subcluster_0_investigation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_SIZE = 50
RANDOM_STATE = 42

STOPWORDS = [
    "і", "й", "та", "або", "але", "що", "як", "це", "для",
    "при", "про", "після", "перед", "між", "через", "від",
    "до", "на", "у", "в", "з", "із", "за", "по", "не", "ні",
    "чи", "же", "його", "її", "їх", "свої", "він", "вона",
    "вони", "також", "ще", "вже", "саме", "може", "буде",
    "був", "була", "було", "були", "має", "мають",
    "зазначив", "повідомив", "розповів", "заявив",
    "йдеться", "зокрема", "сьогодні", "вчора", "нині",
    "року", "роки", "років", "людей", "під", "є",
    "європейська", "правда", "змі"
]


print("\nLoading C3 articles...")

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(df["date"], errors="coerce")
df = df.dropna(subset=["date"]).copy()

# Select only secondary subcluster 0.
cluster = df[df["subcluster"] == 0].copy()

cluster["year"] = cluster["date"].dt.year

print(f"Articles in C3.0: {len(cluster):,}")

# ------------------------------------------------------------
# YEARLY DISTRIBUTION
# ------------------------------------------------------------

yearly_counts = cluster.groupby("year").size()

print("\nYEARLY ARTICLE COUNTS")
print(yearly_counts.to_string())

# ------------------------------------------------------------
# RANDOM HEADLINE SAMPLE PER YEAR
# ------------------------------------------------------------

sample_rows = []

for year in sorted(cluster["year"].unique()):

    yearly_articles = cluster[cluster["year"] == year]

    sample = yearly_articles.sample(
        n=min(SAMPLE_SIZE, len(yearly_articles)),
        random_state=RANDOM_STATE
    )

    print("\n" + "=" * 65)
    print(f"C3.0 — YEAR {year}")
    print(f"Articles available: {len(yearly_articles):,}")
    print(f"Articles sampled: {len(sample)}")
    print("=" * 65)

    for _, row in sample.sort_values("date").iterrows():

        print(
            f"{row['date'].date()} | "
            f"{row['title_original']}"
        )

        sample_rows.append({
            "year": year,
            "date": row["date"],
            "title_original": row["title_original"],
            "link": row["link"]
        })

sample_df = pd.DataFrame(sample_rows)

sample_df.to_csv(
    OUTPUT_DIR / "c3_0_yearly_headline_samples.csv",
    index=False
)

# ------------------------------------------------------------
# YEAR-SPECIFIC KEYWORDS
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("YEAR-SPECIFIC KEYWORDS")
print("=" * 65)

vectorizer = TfidfVectorizer(
    max_features=12000,
    min_df=3,
    max_df=0.85,
    ngram_range=(1, 2),
    stop_words=STOPWORDS,
    token_pattern=r"(?u)\b[а-яА-ЯіїєґІЇЄҐ]{2,}\b"
)

matrix = vectorizer.fit_transform(
    cluster["title_original"].fillna("").astype(str)
)

terms = np.array(vectorizer.get_feature_names_out())

keyword_rows = []

for year in sorted(cluster["year"].unique()):

    mask = cluster["year"].to_numpy() == year

    mean_scores = np.asarray(
        matrix[mask].mean(axis=0)
    ).ravel()

    top_indices = mean_scores.argsort()[::-1][:20]

    print(f"\nYEAR {year}")

    for rank, index in enumerate(top_indices, start=1):

        term = terms[index]
        score = float(mean_scores[index])

        print(f"{rank:2}. {term} ({score:.4f})")

        keyword_rows.append({
            "year": year,
            "rank": rank,
            "keyword": term,
            "mean_tfidf": score
        })

keywords_df = pd.DataFrame(keyword_rows)

keywords_df.to_csv(
    OUTPUT_DIR / "c3_0_yearly_keywords.csv",
    index=False
)

print("\n" + "=" * 65)
print("C3.0 INVESTIGATION COMPLETE")
print("=" * 65)

print(f"\nOutputs saved to:\n{OUTPUT_DIR}")