
import os
import pandas as pd

PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

FILE_PATH = os.path.join(
    PROJECT_DIR,
    "data",
    "processed",
    "preprocessed_articles.csv"
)

print("\nLoading full processed dataset...")

df = pd.read_csv(FILE_PATH)

print("\n========== DATASET VERIFICATION ==========")

print("\nTotal articles:", len(df))

print("\nAvailable columns:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDate range:")

if "date" in df.columns:
    dates = pd.to_datetime(df["date"], errors="coerce")
    print("Earliest:", dates.min())
    print("Latest:", dates.max())

print("\nText column checks:")

for column in ["title_original", "analysis_text"]:
    if column in df.columns:
        print(
            f"{column}:",
            df[column].notna().sum(),
            "non-empty records"
        )

print("\nFirst 3 records:")
print(
    df[["date", "title_original"]].head(3).to_string(index=False)
)

print("\nVerification complete.")