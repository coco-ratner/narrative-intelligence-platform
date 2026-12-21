import pandas as pd
import numpy as np
from pathlib import Path

# Locate project files
project_root = Path(__file__).resolve().parent.parent
data_folder = project_root / "data" / "processed"

embedding_path = data_folder / "sample_embeddings.npy"
metadata_path = data_folder / "embedding_sample.csv"

# Load embeddings and matching article records
embeddings = np.load(embedding_path)
articles = pd.read_csv(metadata_path)

print("Articles loaded:", len(articles))
print("Embedding dimensions:", embeddings.shape)

# Calculate cosine similarity
# Our embeddings are already normalized
similarity_matrix = np.dot(embeddings, embeddings.T)

# Find the most similar article pairs
pairs = []

for i in range(len(articles)):
    for j in range(i + 1, len(articles)):
        pairs.append({
            "article_1": i,
            "article_2": j,
            "similarity": similarity_matrix[i, j],
            "title_1": articles.iloc[i]["title_original"],
            "title_2": articles.iloc[j]["title_original"],
            "date_1": articles.iloc[i]["date"],
            "date_2": articles.iloc[j]["date"],
            "url_1": articles.iloc[i]["link"],
            "url_2": articles.iloc[j]["link"]
        })

# Convert results to DataFrame
results = pd.DataFrame(pairs)

# Sort by similarity
results = results.sort_values(
    "similarity",
    ascending=False
)

# Save results
output_path = data_folder / "similar_article_pairs.csv"
results.head(1000).to_csv(output_path, index=False)

# Display top 10 pairs
print("\n========== TOP 10 SIMILAR ARTICLE PAIRS ==========")

for _, row in results.head(10).iterrows():
    print("\nSimilarity:", round(row["similarity"], 4))
    print("Article 1:", row["title_1"])
    print("Article 2:", row["title_2"])
    print("Date 1:", row["date_1"])
    print("Date 2:", row["date_2"])

# Find the most similar articles to one example article
print("\n========== EXAMPLE ARTICLE SEARCH ==========")

query_index = 0

nearest = np.argsort(
    similarity_matrix[query_index]
)[::-1]

for index in nearest[1:6]:
    print("\nSimilarity:", round(similarity_matrix[query_index, index], 4))
    print("Title:", articles.iloc[index]["title_original"])
    print("Date:", articles.iloc[index]["date"])

print("\nResults saved to:", output_path)