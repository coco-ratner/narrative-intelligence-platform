import pandas as pd
import re
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
data_folder = project_root / "data" / "processed"

input_path = data_folder / "cleaned_articles.csv"
output_path = data_folder / "preprocessed_articles.csv"

df = pd.read_csv(input_path)

# Remove recurring article-formatting labels
labels = [
    "Джерело:",
    "Деталі:",
    "Пряма мова:",
    "Пряма мова Кириленка:",
    "Доповнено:"
]

def clean_text(text):
    if not isinstance(text, str):
        return ""

    for label in labels:
        text = text.replace(label, " ")

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()

df["analysis_text"] = df["text_original"].apply(clean_text)

# Exclude articles without usable text
df = df[df["analysis_text"].str.len() > 100].copy()

df.to_csv(output_path, index=False)

print("========== PREPROCESSING RESULTS ==========")
print("Articles retained:", len(df))
print("Average original text length:",
      round(df["text_original"].str.len().mean(), 2))
print("Average processed text length:",
      round(df["analysis_text"].str.len().mean(), 2))

print("\nExample processed article:")
print(df.iloc[0]["analysis_text"][:1000])

print("\nSaved to:", output_path)