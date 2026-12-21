import os
import re
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from joblib import load


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data", "processed")

METADATA_FILE = os.path.join(
    DATA_DIR, "full_corpus_embedding_metadata.csv"
)

CLUSTERED_FILE = os.path.join(
    DATA_DIR, "full_corpus_clustered_articles.csv"
)

EMBEDDINGS_FILE = os.path.join(
    DATA_DIR, "full_corpus_embeddings.npy"
)

MODEL_FILE = os.path.join(
    DATA_DIR, "full_corpus_best_model.joblib"
)

OUTPUT_DIR = os.path.join(DATA_DIR, "full_corpus_inspection")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------
# UKRAINIAN STOPWORDS AND BOILERPLATE
# --------------------------------------------------

STOPWORDS = [
    "і", "й", "та", "але", "або", "що", "це", "як", "так",
    "для", "до", "від", "на", "у", "в", "з", "із", "за",
    "про", "після", "перед", "між", "при", "через", "без",
    "не", "ні", "же", "би", "б", "чи", "то", "ще",
    "вже", "також", "саме", "дуже", "може", "можуть",
    "буде", "будуть", "був", "була", "було", "були",
    "є", "має", "мають", "який", "яка", "яке", "які",
    "його", "її", "їх", "свої", "свій", "свою",
    "ми", "ви", "вони", "він", "вона", "воно",
    "цей", "ця", "ці", "того", "тому", "такого",
    "тут", "там", "де", "коли", "чому", "тому",
    "один", "одна", "одне", "одні", "два", "три",
    "року", "роки", "рік", "день", "дня",
    "повідомив", "повідомила", "повідомили",
    "заявив", "заявила", "заявили",
    "розповів", "розповіла", "розповіли",
    "зазначив", "зазначила", "зазначили",
    "йдеться", "зокрема", "зараз", "сьогодні",
    "вчора", "завтра", "однак", "водночас"
]


def clean_for_keywords(text):
    """Remove URLs and common publishing boilerplate."""

    text = str(text).lower()

    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"www\.\S+", " ", text)

    text = re.sub(
        r"\b(джерело|деталі|пряма мова|доповнено)\b",
        " ",
        text
    )

    text = re.sub(r"[^\w\s'-]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("\nLoading full-corpus data...")

metadata = pd.read_csv(METADATA_FILE)
clustered = pd.read_csv(CLUSTERED_FILE)

embeddings = np.load(
    EMBEDDINGS_FILE,
    mmap_mode="r"
)

model = load(MODEL_FILE)

print("Metadata rows:", len(metadata))
print("Clustered rows:", len(clustered))
print("Embedding shape:", embeddings.shape)


# --------------------------------------------------
# VALIDATE AND ALIGN ROWS
# --------------------------------------------------

if len(metadata) != len(clustered):
    raise ValueError("Metadata and clustered files have different row counts.")

if len(metadata) != embeddings.shape[0]:
    raise ValueError("Metadata and embeddings have different row counts.")

if "link" not in metadata.columns or "link" not in clustered.columns:
    raise ValueError("Both files must contain a link column.")

if not metadata["link"].equals(clustered["link"]):
    raise ValueError(
        "Row order does not match. Stop and investigate before proceeding."
    )

if "cluster" not in clustered.columns:
    raise ValueError(
        "Could not find a column named 'cluster' in clustered_articles.csv."
    )

df = metadata.copy()
df["cluster"] = clustered["cluster"].astype(int)

# Use the best model's labels as an additional consistency check.
model_labels = model.predict(embeddings)

if not np.array_equal(
    model_labels,
    df["cluster"].to_numpy()
):
    raise ValueError(
        "Saved cluster labels do not match predictions from saved model."
    )

print("Data alignment verified.")
print("Number of clusters:", df["cluster"].nunique())


# --------------------------------------------------
# REPRESENTATIVE ARTICLES AND CENTROID SIMILARITY
# --------------------------------------------------

print("\nCalculating representative articles...")

representative_results = []
cohesion_results = []

labels = df["cluster"].to_numpy()

for cluster_id in sorted(df["cluster"].unique()):

    indices = np.where(labels == cluster_id)[0]

    cluster_vectors = np.asarray(embeddings[indices])

    centroid = cluster_vectors.mean(axis=0)
    centroid = centroid / np.linalg.norm(centroid)

    similarities = cluster_vectors @ centroid

    cohesion_results.append({
        "cluster": cluster_id,
        "article_count": len(indices),
        "average_centroid_similarity": similarities.mean(),
        "median_centroid_similarity": np.median(similarities),
        "similarity_std": similarities.std()
    })

    # Select the 10 articles closest to the centroid.
    top_positions = np.argsort(similarities)[::-1][:10]

    for rank, position in enumerate(top_positions, start=1):

        original_index = indices[position]
        article = df.iloc[original_index]

        representative_results.append({
            "cluster": cluster_id,
            "rank": rank,
            "centroid_similarity": similarities[position],
            "date": article["date"],
            "title_original": article["title_original"],
            "category": article["category"],
            "link": article["link"]
        })


representatives = pd.DataFrame(representative_results)
cohesion = pd.DataFrame(cohesion_results)

representatives.to_csv(
    os.path.join(OUTPUT_DIR, "representative_articles.csv"),
    index=False
)

cohesion.to_csv(
    os.path.join(OUTPUT_DIR, "cluster_cohesion.csv"),
    index=False
)


# --------------------------------------------------
# KEYWORD ANALYSIS
# --------------------------------------------------

print("\nCalculating cluster keywords...")

texts = df["title_original"].fillna("").astype(str)

vectorizer = TfidfVectorizer(
    preprocessor=clean_for_keywords,
    stop_words=STOPWORDS,
    max_features=50000,
    min_df=10,
    max_df=0.80,
    ngram_range=(1, 2),
    sublinear_tf=True
)

tfidf = vectorizer.fit_transform(texts)

terms = np.array(vectorizer.get_feature_names_out())

keyword_results = []

for cluster_id in sorted(df["cluster"].unique()):

    indices = np.where(labels == cluster_id)[0]

    # Average TF-IDF score for each term within the cluster.
    average_scores = np.asarray(
        tfidf[indices].mean(axis=0)
    ).ravel()

    top_indices = np.argsort(average_scores)[::-1][:30]

    for rank, term_index in enumerate(top_indices, start=1):

        keyword_results.append({
            "cluster": cluster_id,
            "rank": rank,
            "keyword": terms[term_index],
            "average_tfidf": average_scores[term_index]
        })


keywords = pd.DataFrame(keyword_results)

keywords.to_csv(
    os.path.join(OUTPUT_DIR, "cluster_keywords.csv"),
    index=False
)


# --------------------------------------------------
# CATEGORY DISTRIBUTION
# --------------------------------------------------

print("\nCalculating category distributions...")

category_results = []

for cluster_id in sorted(df["cluster"].unique()):

    subset = df[df["cluster"] == cluster_id]

    counts = subset["category"].fillna("Unknown").value_counts()

    for category, count in counts.items():

        category_results.append({
            "cluster": cluster_id,
            "category": category,
            "article_count": count,
            "percentage_within_cluster": (
                count / len(subset)
            ) * 100
        })


categories = pd.DataFrame(category_results)

categories.to_csv(
    os.path.join(OUTPUT_DIR, "cluster_category_distribution.csv"),
    index=False
)


# --------------------------------------------------
# MONTHLY ACTIVITY
# --------------------------------------------------

print("\nCalculating monthly activity...")

monthly = (
    df.groupby(["year", "month", "cluster"])
    .size()
    .reset_index(name="article_count")
)

monthly.to_csv(
    os.path.join(OUTPUT_DIR, "cluster_monthly_activity.csv"),
    index=False
)


# --------------------------------------------------
# PRINT SUMMARY
# --------------------------------------------------

print("\n" + "=" * 60)
print("FULL-CORPUS CLUSTER INSPECTION")
print("=" * 60)

print("\nCLUSTER COHESION")

print(
    cohesion.sort_values(
        "average_centroid_similarity",
        ascending=False
    ).round(4).to_string(index=False)
)

print("\nTOP KEYWORDS BY CLUSTER")

for cluster_id in sorted(df["cluster"].unique()):

    subset = keywords[keywords["cluster"] == cluster_id]

    top_terms = subset.head(15)["keyword"].tolist()

    print(f"\nCLUSTER {cluster_id}")
    print(", ".join(top_terms))


print("\nREPRESENTATIVE HEADLINES")

for cluster_id in sorted(df["cluster"].unique()):

    subset = representatives[
        representatives["cluster"] == cluster_id
    ]

    print(f"\nCLUSTER {cluster_id}")

    for _, row in subset.iterrows():

        print(
            f"{int(row['rank'])}. "
            f"{row['title_original']}"
        )


print("\n" + "=" * 60)
print("INSPECTION COMPLETE")
print("=" * 60)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nFiles created:")
print("- representative_articles.csv")
print("- cluster_cohesion.csv")
print("- cluster_keywords.csv")
print("- cluster_category_distribution.csv")
print("- cluster_monthly_activity.csv")
