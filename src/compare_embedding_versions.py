import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

project_root = Path(__file__).resolve().parent.parent
data_folder = project_root / "data" / "processed"

original = np.load(data_folder / "sample_embeddings.npy")
clean = np.load(data_folder / "clean_embeddings.npy")

original_sim = cosine_similarity(original)
clean_sim = cosine_similarity(clean)

# Extract only unique article pairs (exclude diagonal)
upper = np.triu_indices_from(original_sim, k=1)

original_values = original_sim[upper]
clean_values = clean_sim[upper]

print("\n========== ORIGINAL VS CLEANED SIMILARITY ==========")

for name, values in [
    ("Original", original_values),
    ("Cleaned", clean_values)
]:
    print(f"\n{name} embeddings")
    print("Mean:", round(values.mean(), 4))
    print("Median:", round(np.median(values), 4))
    print("95th percentile:", round(np.percentile(values, 95), 4))
    print("99th percentile:", round(np.percentile(values, 99), 4))
    print("Maximum:", round(values.max(), 4))

print("\n========== AVERAGE CHANGE ==========")
print("Mean similarity change:",
      round(clean_values.mean() - original_values.mean(), 4))
print("Median similarity change:",
      round(np.median(clean_values) - np.median(original_values), 4))
