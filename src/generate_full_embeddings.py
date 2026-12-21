
import os
import time
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

INPUT_FILE = os.path.join(
    PROJECT_DIR,
    "data",
    "processed",
    "preprocessed_articles.csv"
)

OUTPUT_DIR = os.path.join(
    PROJECT_DIR,
    "data",
    "processed"
)

EMBEDDING_FILE = os.path.join(
    OUTPUT_DIR,
    "full_corpus_embeddings.npy"
)

METADATA_FILE = os.path.join(
    OUTPUT_DIR,
    "full_corpus_embedding_metadata.csv"
)

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

BATCH_SIZE = 32


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\nLoading full processed dataset...")

df = pd.read_csv(INPUT_FILE)

print("Articles loaded:", len(df))

# Keep the original article order.
df = df.reset_index(drop=True)

# Combine headline and processed article text.
texts = (
    df["title_original"].astype(str)
    + " "
    + df["analysis_text"].astype(str)
).tolist()


# --------------------------------------------------
# 3. LOAD EMBEDDING MODEL
# --------------------------------------------------

print("\nLoading multilingual embedding model...")

model = SentenceTransformer(MODEL_NAME)

print("Model loaded:", MODEL_NAME)
print("Embedding dimensions:", model.get_sentence_embedding_dimension())


# --------------------------------------------------
# 4. CREATE EMBEDDING OUTPUT FILE
# --------------------------------------------------

total_articles = len(texts)
embedding_dimensions = model.get_sentence_embedding_dimension()

print("\nPreparing embedding output...")

# Create a disk-backed array so we don't need to hold
# the entire embedding matrix in memory during processing.
embeddings = np.lib.format.open_memmap(
    EMBEDDING_FILE,
    mode="w+",
    dtype=np.float32,
    shape=(total_articles, embedding_dimensions)
)


# --------------------------------------------------
# 5. GENERATE EMBEDDINGS IN BATCHES
# --------------------------------------------------

print("\nStarting full-corpus embedding generation...")
print("Total articles:", total_articles)
print("Batch size:", BATCH_SIZE)

start_time = time.time()

for start in range(0, total_articles, BATCH_SIZE):

    end = min(start + BATCH_SIZE, total_articles)

    batch_texts = texts[start:end]

    batch_embeddings = model.encode(
        batch_texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings[start:end] = batch_embeddings

    if end % 3200 == 0 or end == total_articles:
        progress = (end / total_articles) * 100

        print(
            f"Processed {end:,}/{total_articles:,} "
            f"articles ({progress:.1f}%)"
        )

# Flush data to disk.
embeddings.flush()

del embeddings

elapsed_time = time.time() - start_time


# --------------------------------------------------
# 6. SAVE ARTICLE METADATA
# --------------------------------------------------

print("\nSaving article metadata...")

metadata_columns = [
    "link",
    "date",
    "title_original",
    "category",
    "year",
    "month"
]

df[metadata_columns].to_csv(
    METADATA_FILE,
    index=False
)


# --------------------------------------------------
# 7. VERIFY OUTPUTS
# --------------------------------------------------

print("\nVerifying generated embeddings...")

saved_embeddings = np.load(
    EMBEDDING_FILE,
    mmap_mode="r"
)

print("Embedding shape:", saved_embeddings.shape)
print("Embedding data type:", saved_embeddings.dtype)

print(
    "First embedding vector norm:",
    np.linalg.norm(saved_embeddings[0])
)

print("\n========== COMPLETED ==========")

print("Articles embedded:", total_articles)
print("Embedding dimensions:", embedding_dimensions)
print(f"Processing time: {elapsed_time / 60:.2f} minutes")

print("\nSaved files:")
print(EMBEDDING_FILE)
print(METADATA_FILE)

print("\nFull-corpus embedding generation complete.")
