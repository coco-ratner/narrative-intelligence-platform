import pandas as pd
from pathlib import Path

# Locate project directories
project_root = Path(__file__).resolve().parent.parent
raw_folder = project_root / "data" / "raw"
processed_folder = project_root / "data" / "processed"

# Load original dataset
df = pd.read_csv(raw_folder / "news_2022-2025.csv")

print("Original article count:", len(df))

# Remove duplicate URLs
df = df.drop_duplicates(subset="link")

# Convert publication dates
df["date"] = pd.to_datetime(
    df["date"],
    format="%d.%m.%Y",
    errors="coerce"
)

# Remove records without a usable date
df = df.dropna(subset=["date"])

# Remove records without a headline
df = df.dropna(subset=["title_original"])

# Remove unnecessary whitespace
text_columns = [
    "title_original",
    "title_ukrainian",
    "text_original",
    "text_ukrainian"
]

for column in text_columns:
    df[column] = df[column].fillna("").str.strip()

# Create year and month columns
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month

# Sort chronologically
df = df.sort_values("date")

# Save cleaned dataset
processed_folder.mkdir(parents=True, exist_ok=True)

output_path = processed_folder / "cleaned_articles.csv"
df.to_csv(output_path, index=False)

print("\n========== CLEANING RESULTS ==========")
print("Remaining articles:", len(df))
print("Date range:", df["date"].min(), "to", df["date"].max())
print("\nArticles per year:")
print(df["year"].value_counts().sort_index())

print("\nArticles per category:")
print(df["category"].value_counts())

print("\nSaved to:", output_path)