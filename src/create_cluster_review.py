import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

project_root = Path(__file__).resolve().parent.parent
data_folder = project_root / "data" / "processed"

embeddings = np.load(data_folder / "clean_embeddings.npy")
df = pd.read_csv(data_folder / "clean_embedding_sample.csv")

model = KMeans(
    n_clusters=9,
    random_state=42,
    n_init=10
)

df["cluster"] = model.fit_predict(embeddings)

similarities = cosine_similarity(
    embeddings,
    model.cluster_centers_
)

review_rows = []

for cluster_id in range(9):

    indices = np.where(df["cluster"].values == cluster_id)[0]

    ranked = indices[
        np.argsort(similarities[indices, cluster_id])[::-1]
    ]

    for index in ranked[:5]:

        row = df.iloc[index]

        article_text = row.get("analysis_text", "")

        review_rows.append({
            "cluster": cluster_id,
            "similarity_to_center": round(
                similarities[index, cluster_id], 4
            ),
            "date": row["date"],
            "title": row["title_original"],
            "category": row["category"],
            "article_excerpt": str(article_text)[:800],
            "url": row["link"],
            "analyst_topic": "",
            "analyst_framing": "",
            "confidence": ""
        })

review_df = pd.DataFrame(review_rows)

output_path = data_folder / "cluster_review.csv"
review_df.to_csv(output_path, index=False)

print("Cluster review file created.")
print("Articles included:", len(review_df))
print("Saved to:", output_path)
