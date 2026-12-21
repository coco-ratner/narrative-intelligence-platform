from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data" / "processed"

METADATA_FILE = DATA_DIR / "full_corpus_embedding_metadata.csv"
CLUSTER_FILE = DATA_DIR / "full_corpus_clustered_articles.csv"
EMBEDDING_FILE = DATA_DIR / "full_corpus_embeddings.npy"

OUTPUT_DIR = DATA_DIR / "full_corpus_inspection" / "c3_secondary_clustering"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_CLUSTER = 3
K_VALUES = [3, 4, 5, 6, 7]

RANDOM_STATE = 42
EVALUATION_SAMPLE_SIZE = 3000
BATCH_SIZE = 1024


# ============================================================
# UKRAINIAN STOPWORDS AND COMMON NOISE TERMS
# ============================================================

UKRAINIAN_STOPWORDS = [
    "і", "й", "та", "або", "але", "що", "як", "це", "ця", "цей",
    "ці", "того", "тому", "так", "для", "при", "про", "після",
    "перед", "між", "через", "від", "до", "на", "у", "в", "з",
    "із", "за", "по", "не", "ні", "чи", "же", "би", "б", "то",
    "його", "її", "їх", "їхній", "свої", "свій", "свою", "своє",
    "він", "вона", "вони", "ми", "ви", "я", "мене", "нас",
    "них", "ним", "ними", "який", "яка", "яке", "які", "також",
    "ще", "вже", "саме", "дуже", "може", "можуть", "буде",
    "будуть", "був", "була", "було", "були", "стало", "стали",
    "має", "мають", "мати", "зазначив", "зазначила",
    "повідомив", "повідомила", "розповів", "розповіла",
    "заявив", "заявила", "йдеться", "зокрема", "сьогодні",
    "вчора", "нині", "однак", "зараз", "року", "роки",
    "років", "місяця", "дня", "днів", "людей", "під",
    "є", "ова"
]


# ============================================================
# LOAD AND VERIFY DATA
# ============================================================

print("\nLoading metadata, cluster assignments, and embeddings...")

metadata = pd.read_csv(METADATA_FILE)
cluster_data = pd.read_csv(CLUSTER_FILE)

embeddings = np.load(EMBEDDING_FILE, mmap_mode="r")

required_metadata_columns = {"link", "title_original"}
required_cluster_columns = {"link", "cluster"}

if not required_metadata_columns.issubset(metadata.columns):
    raise ValueError(
        f"Metadata is missing required columns: "
        f"{required_metadata_columns - set(metadata.columns)}"
    )

if not required_cluster_columns.issubset(cluster_data.columns):
    raise ValueError(
        f"Cluster file is missing required columns: "
        f"{required_cluster_columns - set(cluster_data.columns)}"
    )

if len(metadata) != embeddings.shape[0]:
    raise ValueError(
        "Metadata and embedding row counts do not match."
    )

if metadata["link"].duplicated().any():
    raise ValueError("Duplicate article links found in metadata.")

if cluster_data["link"].duplicated().any():
    raise ValueError("Duplicate article links found in cluster assignments.")

# Align cluster labels to metadata using article links.
cluster_lookup = cluster_data.set_index("link")["cluster"]
metadata["cluster"] = metadata["link"].map(cluster_lookup)

if metadata["cluster"].isna().any():
    raise ValueError(
        "Some metadata articles do not have matching cluster assignments."
    )

if len(cluster_data) != len(metadata):
    raise ValueError(
        "The metadata and cluster assignment files have different row counts."
    )

print(f"Articles in metadata: {len(metadata):,}")
print(f"Embedding dimensions: {embeddings.shape}")
print("Article-to-embedding alignment verified using metadata row order.")


# ============================================================
# SELECT C3
# ============================================================

c3_indices = np.where(metadata["cluster"].to_numpy() == TARGET_CLUSTER)[0]

if len(c3_indices) == 0:
    raise ValueError(f"No articles found in primary cluster C{TARGET_CLUSTER}.")

c3_articles = metadata.iloc[c3_indices].copy().reset_index(drop=True)

# Load only the C3 embedding rows into memory.
c3_embeddings = np.asarray(embeddings[c3_indices], dtype=np.float32)

print(f"\nArticles in primary cluster C{TARGET_CLUSTER}: {len(c3_articles):,}")
print(f"C3 embedding matrix: {c3_embeddings.shape}")


# ============================================================
# CREATE A FIXED EVALUATION SAMPLE
# ============================================================

rng = np.random.default_rng(RANDOM_STATE)

evaluation_size = min(EVALUATION_SAMPLE_SIZE, len(c3_articles))
evaluation_indices = rng.choice(
    len(c3_articles),
    size=evaluation_size,
    replace=False
)

evaluation_embeddings = c3_embeddings[evaluation_indices]

print(f"\nEvaluation sample size: {evaluation_size:,}")


# ============================================================
# TEST DIFFERENT SUBCLUSTER COUNTS
# ============================================================

experiment_results = []
models = {}

print("\nTesting secondary cluster counts...")

for k in K_VALUES:

    print(f"\nTraining C3 subclustering model with K={k}...")

    model = MiniBatchKMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        batch_size=BATCH_SIZE,
        max_iter=100,
        n_init=5
    )

    model.fit(c3_embeddings)

    # Evaluate the model on the same fixed sample for every K.
    evaluation_labels = model.labels_[evaluation_indices]

    silhouette = silhouette_score(
        evaluation_embeddings,
        evaluation_labels,
        metric="cosine"
    )

    counts = np.bincount(model.labels_, minlength=k)

    experiment_results.append({
        "k": k,
        "silhouette_cosine": silhouette,
        "smallest_subcluster": int(counts.min()),
        "largest_subcluster": int(counts.max()),
        "number_of_subclusters": k
    })

    models[k] = model

    print(
        f"K={k} | "
        f"Silhouette={silhouette:.4f} | "
        f"Smallest={counts.min():,} | "
        f"Largest={counts.max():,}"
    )


# ============================================================
# SELECT THE BEST MODEL
# ============================================================

experiments = pd.DataFrame(experiment_results)
experiments = experiments.sort_values(
    "silhouette_cosine",
    ascending=False
).reset_index(drop=True)

best_k = int(experiments.iloc[0]["k"])
best_model = models[best_k]

print(f"\nBest tested K based on cosine silhouette: {best_k}")


# ============================================================
# ASSIGN SECONDARY CLUSTERS
# ============================================================

c3_articles["subcluster"] = best_model.labels_

c3_articles.to_csv(
    OUTPUT_DIR / "c3_subclustered_articles.csv",
    index=False
)

experiments.to_csv(
    OUTPUT_DIR / "c3_subcluster_experiments.csv",
    index=False
)

joblib.dump(
    best_model,
    OUTPUT_DIR / "c3_subcluster_best_model.joblib"
)


# ============================================================
# CALCULATE SUBCLUSTER COHESION AND SIZE
# ============================================================

normalized_embeddings = normalize(c3_embeddings)
normalized_centroids = normalize(best_model.cluster_centers_)

subcluster_summary = []

for subcluster_id in range(best_k):

    mask = best_model.labels_ == subcluster_id
    cluster_vectors = normalized_embeddings[mask]

    centroid = normalized_centroids[subcluster_id]

    similarities = cluster_vectors @ centroid

    count = int(mask.sum())

    subcluster_summary.append({
        "subcluster": subcluster_id,
        "article_count": count,
        "share_of_C3": count / len(c3_articles),
        "average_centroid_similarity": float(similarities.mean()),
        "median_centroid_similarity": float(np.median(similarities)),
        "similarity_std": float(similarities.std())
    })

summary_df = pd.DataFrame(subcluster_summary)

summary_df.to_csv(
    OUTPUT_DIR / "c3_subcluster_summary.csv",
    index=False
)


# ============================================================
# EXTRACT KEYWORDS FROM HEADLINES
# ============================================================

print("\nExtracting subcluster keywords...")

headlines = c3_articles["title_original"].fillna("").astype(str)

vectorizer = TfidfVectorizer(
    max_features=10000,
    min_df=5,
    max_df=0.80,
    ngram_range=(1, 2),
    stop_words=UKRAINIAN_STOPWORDS,
    token_pattern=r"(?u)\b[а-яА-ЯіїєґІЇЄҐ]{2,}\b"
)

tfidf_matrix = vectorizer.fit_transform(headlines)
terms = np.array(vectorizer.get_feature_names_out())

keyword_rows = []

for subcluster_id in range(best_k):

    mask = c3_articles["subcluster"].to_numpy() == subcluster_id

    mean_scores = np.asarray(
        tfidf_matrix[mask].mean(axis=0)
    ).ravel()

    top_indices = mean_scores.argsort()[::-1][:15]

    for rank, term_index in enumerate(top_indices, start=1):
        keyword_rows.append({
            "subcluster": subcluster_id,
            "rank": rank,
            "keyword": terms[term_index],
            "mean_tfidf": float(mean_scores[term_index])
        })

keywords_df = pd.DataFrame(keyword_rows)

keywords_df.to_csv(
    OUTPUT_DIR / "c3_subcluster_keywords.csv",
    index=False
)


# ============================================================
# SELECT REPRESENTATIVE ARTICLES
# ============================================================

print("\nSelecting representative articles...")

representative_rows = []

for subcluster_id in range(best_k):

    indices = np.where(
        best_model.labels_ == subcluster_id
    )[0]

    centroid = normalized_centroids[subcluster_id]

    similarities = normalized_embeddings[indices] @ centroid

    # Select up to 10 articles closest to the centroid.
    top_positions = np.argsort(similarities)[::-1][:10]

    for rank, position in enumerate(top_positions, start=1):

        article_index = indices[position]
        article = c3_articles.iloc[article_index]

        representative_rows.append({
            "subcluster": subcluster_id,
            "rank": rank,
            "centroid_similarity": float(similarities[position]),
            "date": article.get("date", ""),
            "title_original": article["title_original"],
            "category": article.get("category", ""),
            "link": article["link"]
        })

representatives_df = pd.DataFrame(representative_rows)

representatives_df.to_csv(
    OUTPUT_DIR / "c3_subcluster_representatives.csv",
    index=False
)


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 60)
print("C3 SECONDARY CLUSTERING COMPLETE")
print("=" * 60)

print(f"\nPrimary cluster analyzed: C{TARGET_CLUSTER}")
print(f"Articles analyzed: {len(c3_articles):,}")
print(f"Selected secondary cluster count: {best_k}")

print("\nMODEL COMPARISON")
print(experiments.to_string(index=False))

print("\nSUBCLUSTER SUMMARY")
print(summary_df.to_string(index=False))

print("\nTOP KEYWORDS BY SUBCLUSTER")

for subcluster_id in range(best_k):

    terms_for_cluster = keywords_df[
        keywords_df["subcluster"] == subcluster_id
    ]["keyword"].tolist()

    print(f"\nSubcluster {subcluster_id}:")
    print(", ".join(terms_for_cluster))

print("\nREPRESENTATIVE HEADLINES")

for subcluster_id in range(best_k):

    print(f"\n--- SUBCLUSTER {subcluster_id} ---")

    subset = representatives_df[
        representatives_df["subcluster"] == subcluster_id
    ]

    for _, row in subset.head(5).iterrows():
        print(f"- {row['title_original']}")

print(f"\nAll outputs saved to:\n{OUTPUT_DIR}")
