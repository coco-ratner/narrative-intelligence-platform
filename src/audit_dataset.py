import pandas as pd
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent

file_path = project_root / "data" / "processed" / "cleaned_articles.csv"

df = pd.read_csv(file_path)

print("\n========== DATA QUALITY AUDIT ==========")

# 1. Missing values
print("\nMISSING VALUES")
print(df.isna().sum())

# 2. Empty text fields
print("\nEMPTY TEXT FIELDS")

for column in ["title_original", "text_original",
               "title_ukrainian", "text_ukrainian"]:
    if column in df.columns:
        empty = df[column].fillna("").astype(str).str.strip().eq("").sum()
        print(f"{column}: {empty:,} empty records")

# 3. Article text lengths
print("\nARTICLE TEXT LENGTHS")

df["text_length"] = (
    df["text_original"].fillna("").astype(str).str.len()
)

print(df["text_length"].describe())

# 4. Category distribution
print("\nCATEGORY DISTRIBUTION")
print(df["category"].value_counts())

# 5. Date distribution
print("\nMONTHLY ARTICLE COUNTS")

df["date"] = pd.to_datetime(df["date"], errors="coerce")

print(
    df.groupby(df["date"].dt.to_period("M"))
    .size()
    .to_string()
)

# 6. Inspect actual article samples
print("\nSAMPLE ARTICLES")

for _, row in df.head(5).iterrows():
    print("\n----------------------------")
    print("DATE:", row["date"])
    print("CATEGORY:", row["category"])
    print("ORIGINAL TITLE:", row["title_original"])
    print("ORIGINAL TEXT:", str(row["text_original"])[:400])
    print("UKRAINIAN TEXT:", str(row["text_ukrainian"])[:300])

print("\n========== AUDIT COMPLETE ==========")
