import pandas as pd
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

project_root = Path(__file__).resolve().parent.parent
data_folder = project_root / "data" / "processed"

input_path = data_folder / "preprocessed_articles.csv"
output_path = data_folder / "clean_embeddings.npy"
metadata_path = data_folder / "clean_embedding_sample.csv"

df = pd.read_csv(input_path)

# Use the same 500 articles as the original experiment
original_sample = pd.read_csv(
    data_folder / "embedding_sample.csv"
)

sample = original_sample[["link"]].merge(
    df,
    on="link",
    how="inner"
)

texts = (
    sample["title_original"].fillna("") + ". " +
    sample["analysis_text"].fillna("")
).tolist()

print("Loading multilingual model...")

model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

print("Generating clean embeddings...")

embeddings = model.encode(
    texts,
    batch_size=16,
    show_progress_bar=True,
    normalize_embeddings=True
)

np.save(output_path, embeddings)
sample.to_csv(metadata_path, index=False)

print("\n========== CLEAN EMBEDDING RESULTS ==========")
print("Articles processed:", len(texts))
print("Embedding dimensions:", embeddings.shape)
print("Saved embeddings:", output_path)
print("Saved metadata:", metadata_path)
