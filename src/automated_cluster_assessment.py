
import re
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


# =====================================================
# 1. FILE PATHS
# =====================================================

CLUSTER_FILE = "data/processed/clustered_articles.csv"
EMBEDDING_FILE = "data/processed/clean_embedding_sample.csv"
VECTOR_FILE = "data/processed/clean_embeddings.npy"

OUTPUT_SUMMARY = "data/processed/cluster_assessment_summary.csv"
OUTPUT_KEYWORDS = "data/processed/cluster_keywords.csv"
OUTPUT_ARTICLES = "data/processed/cluster_article_assessment.csv"


# =====================================================
# 2. TEXT CLEANING
# =====================================================

UKRAINIAN_STOPWORDS = [
    "і", "й", "та", "або", "але", "що", "це",
    "як", "для", "від", "до", "на", "у", "в",
    "з", "із", "за", "про", "після", "перед",
    "при", "не", "так", "також", "був", "була",
    "було", "буде", "який", "яка", "яке", "які",
    "його", "її", "їх", "ми", "вони", "він",
    "вона", "воно", "цей", "ця", "ці", "свої",
    "свій", "свою", "своє", "того", "тому",
    "тут", "там", "ще", "уже", "дуже", "може",
    "можуть", "повідомив", "повідомила",
    "повідомили", "зазначив", "зазначила",
    "заявив", "заявила", "розповів",
    "розповіла", "йдеться", "стало", "стали",
    "має", "мають", "будуть", "більше", "менше",
    "один", "одна", "одні", "року", "роки",
    "років", "день", "дня", "днів",

    # Common website and publishing boilerplate
    "редакція", "медіа", "редактор", "засновник",
    "матеріали", "плашкою", "рекламними",
    "реклама", "сайту", "видань", "гіперпосилання",
    "інтернет", "видання", "автор", "автори"
]


def clean_boilerplate(text):

    text = str(text)

    # Remove common publishing and advertising notices.
    patterns = [
        r"(?im)^.*(?:матеріали сайту|інтернет[- ]видань).*?$",
        r"(?im)^.*(?:редакція|засновник|редактор)\s*[:\-].*$",
        r"(?im)^.*(?:матеріали з плашкою|матеріали.*є рекламними).*$",
        r"(?im)^.*(?:гіперпосилання.*економічну правду).*$",
    ]

    for pattern in patterns:
        text = re.sub(pattern, " ", text)

    # Remove recurring advertising phrases.
    text = re.sub(
        r"(?iu)матеріали\s+з\s+плашкою\s+реклама",
        " ",
        text
    )

    # Normalize whitespace.
    text = re.sub(r"\s+", " ", text).strip()

    return text


# =====================================================
# 3. LOAD DATA
# =====================================================

print("\n========== AUTOMATED CLUSTER ASSESSMENT ==========\n")

df = pd.read_csv(CLUSTER_FILE)
embedding_df = pd.read_csv(EMBEDDING_FILE)
embeddings = np.load(VECTOR_FILE)

required_columns = [
    "link",
    "cluster",
    "title_original",
    "analysis_text"
]

missing = [
    column for column in required_columns
    if column not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

if "link" not in embedding_df.columns:
    raise ValueError("Embedding sample is missing the link column.")

if len(embedding_df) != len(embeddings):
    raise ValueError(
        "Embedding CSV and NumPy array have different row counts."
    )

if embedding_df["link"].duplicated().any():
    raise ValueError("Duplicate links found in embedding sample.")

if df["link"].duplicated().any():
    raise ValueError("Duplicate links found in clustered articles.")

# Match each article to its correct embedding vector.
embedding_positions = {
    link: position
    for position, link in enumerate(embedding_df["link"])
}

df["embedding_position"] = df["link"].map(embedding_positions)

if df["embedding_position"].isna().any():
    raise ValueError(
        "Some clustered articles could not be matched to embeddings."
    )

df["embedding_position"] = df["embedding_position"].astype(int)

print(f"Articles loaded: {len(df)}")
print(f"Embedding dimensions: {embeddings.shape}")
print(f"Clusters found: {df['cluster'].nunique()}")
print("All article embeddings successfully matched.")


# =====================================================
# 4. PREPARE TEXT FOR KEYWORD EXTRACTION
# =====================================================

df["clean_title"] = (
    df["title_original"]
    .fillna("")
    .apply(clean_boilerplate)
)

df["clean_text"] = (
    df["analysis_text"]
    .fillna("")
    .apply(clean_boilerplate)
)

df["combined_text"] = (
    df["clean_title"] + " " + df["clean_text"]
).str.strip()

vectorizer = TfidfVectorizer(
    stop_words=UKRAINIAN_STOPWORDS,
    ngram_range=(1, 2),
    max_features=15000,
    min_df=3,
    max_df=0.80,
    token_pattern=r"(?u)\b[^\W\d_][^\W\d_]+\b"
)

tfidf_matrix = vectorizer.fit_transform(
    df["combined_text"]
)

feature_names = vectorizer.get_feature_names_out()

print("Cleaned keyword extraction completed.")


# =====================================================
# 5. CALCULATE CLUSTER SIMILARITY
# =====================================================

# Reorder vectors to match clustered_articles.csv.
X = embeddings[df["embedding_position"].to_numpy()]

# Normalize vectors so cosine similarity can be calculated.
X_normalized = normalize(X)

summary_results = []
keyword_results = []
article_results = []

clusters = sorted(df["cluster"].unique())

for cluster_id in clusters:

    cluster_mask = (
        df["cluster"].to_numpy() == cluster_id
    )

    cluster_df = df.loc[cluster_mask].copy()

    cluster_vectors = X_normalized[cluster_mask]

    # Calculate the cluster centroid.
    centroid = cluster_vectors.mean(axis=0)

    centroid = normalize(centroid.reshape(1, -1))[0]

    # Cosine similarity between every article and centroid.
    similarities = cluster_vectors @ centroid

    average_similarity = float(np.mean(similarities))
    median_similarity = float(np.median(similarities))
    std_similarity = float(np.std(similarities))

    min_similarity = float(np.min(similarities))
    max_similarity = float(np.max(similarities))

    # =================================================
    # 6. EXTRACT TOP KEYWORDS
    # =================================================

    positions = np.flatnonzero(cluster_mask)

    cluster_tfidf = tfidf_matrix[positions]

    mean_scores = np.asarray(
        cluster_tfidf.mean(axis=0)
    ).flatten()

    top_indices = np.argsort(mean_scores)[::-1]

    top_keywords = []

    for index in top_indices:

        if mean_scores[index] <= 0:
            continue

        keyword = feature_names[index]

        top_keywords.append(
            (keyword, float(mean_scores[index]))
        )

        if len(top_keywords) == 20:
            break

    for keyword, score in top_keywords:

        keyword_results.append({
            "cluster": cluster_id,
            "keyword": keyword,
            "tfidf_score": score
        })

    # =================================================
    # 7. CATEGORY ANALYSIS
    # =================================================

    if "category" in cluster_df.columns:

        category_counts = cluster_df["category"].value_counts()

        category_count = len(category_counts)

        dominant_category = category_counts.index[0]

        dominant_category_share = (
            category_counts.iloc[0] / len(cluster_df)
        )

        top_categories = "; ".join(
            f"{name} ({count})"
            for name, count in category_counts.head(5).items()
        )

    else:

        category_count = np.nan
        dominant_category = "Unavailable"
        dominant_category_share = np.nan
        top_categories = "Unavailable"

    # =================================================
    # 8. REPRESENTATIVE ARTICLES
    # =================================================

    cluster_df["calculated_similarity"] = similarities

    representatives = cluster_df.sort_values(
        "calculated_similarity",
        ascending=False
    ).head(5)

    representative_titles = representatives[
        "title_original"
    ].tolist()

    # Save individual article scores.
    for _, article in cluster_df.iterrows():

        article_results.append({
            "cluster": cluster_id,
            "date": article.get("date", ""),
            "title": article["title_original"],
            "similarity_to_center": article[
                "calculated_similarity"
            ],
            "link": article["link"]
        })

    # =================================================
    # 9. SAVE CLUSTER SUMMARY
    # =================================================

    summary_results.append({

        "cluster": cluster_id,

        "article_count": len(cluster_df),

        "average_similarity_to_center": average_similarity,

        "median_similarity_to_center": median_similarity,

        "similarity_standard_deviation": std_similarity,

        "minimum_similarity": min_similarity,

        "maximum_similarity": max_similarity,

        "unique_categories": category_count,

        "dominant_category": dominant_category,

        "dominant_category_share": dominant_category_share,

        "top_categories": top_categories,

        "top_keywords": "; ".join(
            keyword for keyword, score in top_keywords[:15]
        ),

        "representative_headlines": " | ".join(
            representative_titles
        )

    })

    # =================================================
    # 10. PRINT RESULTS
    # =================================================

    print("\n" + "=" * 65)
    print(f"CLUSTER {cluster_id}")
    print("=" * 65)

    print(f"Articles: {len(cluster_df)}")

    print(
        f"Average cosine similarity: {average_similarity:.4f}"
    )

    print(
        f"Median cosine similarity: {median_similarity:.4f}"
    )

    print(
        f"Similarity standard deviation: {std_similarity:.4f}"
    )

    print(f"Unique original categories: {category_count}")

    print(
        f"Dominant category share: "
        f"{dominant_category_share:.1%}"
        if not pd.isna(dominant_category_share)
        else "Dominant category share unavailable"
    )

    print("\nTop keywords:")

    for keyword, score in top_keywords[:15]:
        print(f" - {keyword} ({score:.4f})")

    print("\nRepresentative headlines:")

    for title in representative_titles:
        print(f" - {title}")


# =====================================================
# 11. EXPORT RESULTS
# =====================================================

summary_df = pd.DataFrame(summary_results)

keywords_df = pd.DataFrame(keyword_results)

articles_df = pd.DataFrame(article_results)

summary_df.to_csv(
    OUTPUT_SUMMARY,
    index=False,
    encoding="utf-8-sig"
)

keywords_df.to_csv(
    OUTPUT_KEYWORDS,
    index=False,
    encoding="utf-8-sig"
)

articles_df.to_csv(
    OUTPUT_ARTICLES,
    index=False,
    encoding="utf-8-sig"
)


# =====================================================
# 12. FINAL OVERVIEW
# =====================================================

print("\n" + "=" * 65)
print("AUTOMATED ASSESSMENT COMPLETE")
print("=" * 65)

print("\nCluster overview:\n")

print(
    summary_df[
        [
            "cluster",
            "article_count",
            "average_similarity_to_center",
            "similarity_standard_deviation",
            "unique_categories"
        ]
    ].round(4).to_string(index=False)
)

print("\nFiles saved:")

print(OUTPUT_SUMMARY)
print(OUTPUT_KEYWORDS)
print(OUTPUT_ARTICLES)

print("\n====================================================")
