
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity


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

OUTPUT_DIR = C4_DIR / "inspection"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("Loading C4 subcluster data...")

metadata = pd.read_csv(
    DATA_DIR / "full_corpus_embedding_metadata.csv"
)

subclusters = pd.read_csv(
    C4_DIR / "c4_subclustered_articles.csv"
)

embeddings = np.load(
    DATA_DIR / "full_corpus_embeddings.npy",
    mmap_mode="r"
)

if subclusters["link"].duplicated().any():
    raise ValueError("Duplicate article links in C4 data.")

if len(subclusters) != 12117:
    raise ValueError("Unexpected C4 article count.")

# Map each article to its original embedding row.
metadata_indices = pd.Series(
    np.arange(len(metadata)),
    index=metadata["link"]
)

embedding_indices = subclusters["link"].map(metadata_indices)

if embedding_indices.isna().any():
    raise ValueError("Some C4 articles could not be matched to embeddings.")

embedding_indices = embedding_indices.to_numpy(dtype=int)

X = np.asarray(
    embeddings[embedding_indices],
    dtype=np.float32
)

labels = subclusters["subcluster"].to_numpy()

print(f"Articles loaded: {len(subclusters):,}")
print(f"Embedding matrix: {X.shape}")


# --------------------------------------------------
# 3. CALCULATE SUBCLUSTER COHESION
# --------------------------------------------------

print("\nCalculating subcluster cohesion...")

cohesion_results = []

for cluster_id in sorted(np.unique(labels)):

    mask = labels == cluster_id

    cluster_vectors = X[mask]

    centroid = cluster_vectors.mean(axis=0)

    centroid = centroid / np.linalg.norm(centroid)

    similarities = cosine_similarity(
        cluster_vectors,
        centroid.reshape(1, -1)
    ).flatten()

    cohesion_results.append({
        "subcluster": cluster_id,
        "article_count": int(mask.sum()),
        "average_centroid_similarity": similarities.mean(),
        "median_centroid_similarity": np.median(similarities),
        "std_centroid_similarity": similarities.std()
    })

cohesion = pd.DataFrame(cohesion_results)

cohesion.to_csv(
    OUTPUT_DIR / "c4_subcluster_cohesion.csv",
    index=False
)


# --------------------------------------------------
# 4. EXTRACT KEYWORDS FROM HEADLINES
# --------------------------------------------------

print("\nExtracting headline keywords...")

stopwords = [
    "це", "що", "як", "для", "про", "після", "перед",
    "який", "яка", "яке", "які", "також", "його",
    "її", "їх", "свої", "свою", "своє", "буде",
    "будуть", "може", "можуть", "стало", "стали",
    "заявив", "заявила", "повідомив", "повідомила",
    "розповів", "розповіла", "каже", "кажуть",
    "україни", "україні", "україну", "український",
    "українська", "українські", "росії", "росія",
    "російський", "російська", "сша", "європейська",
    "правда", "європейська правда", "змі"
]

headlines = (
    subclusters["title_original"]
    .fillna("")
    .astype(str)
)

vectorizer = TfidfVectorizer(
    max_features=15000,
    ngram_range=(1, 2),
    min_df=5,
    max_df=0.80,
    stop_words=stopwords,
    token_pattern=r"(?u)\b[а-яА-ЯіїєґІЇЄҐa-zA-Z]{2,}\b"
)

tfidf = vectorizer.fit_transform(headlines)

terms = np.array(vectorizer.get_feature_names_out())

keyword_results = []

for cluster_id in sorted(np.unique(labels)):

    mask = labels == cluster_id

    mean_scores = np.asarray(
        tfidf[mask].mean(axis=0)
    ).flatten()

    top_indices = mean_scores.argsort()[::-1][:25]

    for rank, term_index in enumerate(top_indices, start=1):

        keyword_results.append({
            "subcluster": cluster_id,
            "rank": rank,
            "keyword": terms[term_index],
            "tfidf_score": mean_scores[term_index]
        })

keywords = pd.DataFrame(keyword_results)

keywords.to_csv(
    OUTPUT_DIR / "c4_subcluster_keywords.csv",
    index=False
)


# --------------------------------------------------
# 5. REPRESENTATIVE HEADLINES
# --------------------------------------------------

print("\nIdentifying representative articles...")

representative_results = []

for cluster_id in sorted(np.unique(labels)):

    mask = labels == cluster_id

    cluster_vectors = X[mask]

    centroid = cluster_vectors.mean(axis=0)

    centroid = centroid / np.linalg.norm(centroid)

    similarities = cosine_similarity(
        cluster_vectors,
        centroid.reshape(1, -1)
    ).flatten()

    cluster_articles = subclusters.loc[mask].copy()

    cluster_articles["centroid_similarity"] = similarities

    representatives = cluster_articles.sort_values(
        "centroid_similarity",
        ascending=False
    ).head(30)

    representative_results.append(representatives)

representatives = pd.concat(
    representative_results,
    ignore_index=True
)

representatives.to_csv(
    OUTPUT_DIR / "c4_subcluster_representatives.csv",
    index=False
)


# --------------------------------------------------
# 6. CATEGORY DISTRIBUTIONS
# --------------------------------------------------

print("\nCalculating category distributions...")

category_distribution = (
    subclusters
    .groupby(["subcluster", "category"])
    .size()
    .reset_index(name="article_count")
)

category_distribution["percentage"] = (
    category_distribution["article_count"]
    / category_distribution.groupby("subcluster")["article_count"]
        .transform("sum")
    * 100
)

category_distribution = category_distribution.sort_values(
    ["subcluster", "article_count"],
    ascending=[True, False]
)

category_distribution.to_csv(
    OUTPUT_DIR / "c4_subcluster_category_distribution.csv",
    index=False
)


# --------------------------------------------------
# 7. PRINT RESULTS
# --------------------------------------------------

print("\n" + "=" * 65)
print("C4 SUBCLUSTER INSPECTION")
print("=" * 65)

for cluster_id in sorted(np.unique(labels)):

    print("\n" + "#" * 65)
    print(f"SUBCLUSTER C4.{cluster_id}")
    print("#" * 65)

    cluster_cohesion = cohesion[
        cohesion["subcluster"] == cluster_id
    ].iloc[0]

    print(
        f"\nArticles: {cluster_cohesion['article_count']:,}"
    )

    print(
        "Average centroid similarity: "
        f"{cluster_cohesion['average_centroid_similarity']:.4f}"
    )

    print("\nTOP KEYWORDS:")

    cluster_keywords = keywords[
        keywords["subcluster"] == cluster_id
    ].head(20)

    print(
        ", ".join(cluster_keywords["keyword"].tolist())
    )

    print("\nTOP CATEGORIES:")

    cluster_categories = category_distribution[
        category_distribution["subcluster"] == cluster_id
    ].head(10)

    print(
        cluster_categories[
            ["category", "article_count", "percentage"]
        ].to_string(index=False)
    )

    print("\nREPRESENTATIVE HEADLINES:")

    cluster_representatives = representatives[
        representatives["subcluster"] == cluster_id
    ].head(15)

    for _, article in cluster_representatives.iterrows():

        print(
            f"\n{article['date']} | "
            f"Similarity: {article['centroid_similarity']:.3f}"
        )

        print(article["title_original"])


# --------------------------------------------------
# 8. FINISH
# --------------------------------------------------

print("\n" + "=" * 65)
print("C4 INSPECTION COMPLETE")
print("=" * 65)

print(f"\nOutput files saved to:\n{OUTPUT_DIR}")
