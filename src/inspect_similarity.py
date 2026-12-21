import pandas as pd
import numpy as np
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
data_folder = project_root / "data" / "processed"

embeddings = np.load(data_folder / "sample_embeddings.npy")
articles = pd.read_csv(data_folder / "embedding_sample.csv")

# Calculate similarity between every pair
similarity_matrix = np.dot(embeddings, embeddings.T)

# Get the unique article pairs
i_indices, j_indices = np.triu_indices(len(articles), k=1)
scores = similarity_matrix[i_indices, j_indices]

print("\n========== SIMILARITY SCORE DISTRIBUTION ==========")
print(pd.Series(scores).describe(percentiles=[
    0.25, 0.50, 0.75, 0.90, 0.95, 0.99
]))

# Find the 10 most similar pairs
top_indices = np.argsort(scores)[::-1][:10]

print("\n========== TOP 10 PAIRS: TEXT INSPECTION ==========")

for position in top_indices:
    i = i_indices[position]
    j = j_indices[position]

    article_1 = articles.iloc[i]
    article_2 = articles.iloc[j]

    print("\n" + "=" * 70)
    print("SIMILARITY:", round(scores[position], 4))

    print("\nARTICLE 1:", article_1["title_original"])
    print("DATE:", article_1["date"])
    print("TEXT:", str(article_1["text_original"])[:700])

    print("\nARTICLE 2:", article_2["title_original"])
    print("DATE:", article_2["date"])
    print("TEXT:", str(article_2["text_original"])[:700])

print("\n========== INSPECTION COMPLETE ==========")