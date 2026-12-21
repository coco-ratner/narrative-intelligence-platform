import pandas as pd
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

# Project paths
project_root = Path(__file__).resolve().parent.parent

input_path = (
    project_root / "data" / "processed" / "cleaned_articles.csv"
)

output_folder = project_root / "data" / "processed"
output_path = output_folder / "sample_embeddings.npy"
metadata_path = output_folder / "embedding_sample.csv"

# Load data
df = pd.read_csv(input_path)

# Remove articles without text
df = df[df["text_original"].notna()]
df = df[df["text_original"].str.strip() != ""]

# Select a reproducible sample
sample = df.sample(n=min(500, len(df)), random_state=42).copy()

# Combine headline and article text
texts = (
    sample["title_original"].fillna("") + ". " +
    sample["text_original"].fillna("")
).tolist()

# Load multilingual model
print("Loading multilingual model...")

model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# Generate embeddings
print("Generating embeddings...")

embeddings = model.encode(
    texts,
    batch_size=16,
    show_progress_bar=True,
    normalize_embeddings=True
)

# Save numerical vectors
np.save(output_path, embeddings)

# Save matching article metadata
sample.to_csv(metadata_path, index=False)

print("\n========== EMBEDDING RESULTS ==========")
print("Articles processed:", len(texts))
print("Embedding dimensions:", embeddings.shape)
print("Embedding file:", output_path)
print("Metadata file:", metadata_path)
print("First embedding preview:", embeddings[0][:10])