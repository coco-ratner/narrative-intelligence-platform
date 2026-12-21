import pandas as pd
from pathlib import Path
from urllib.parse import urlparse
from collections import Counter
from langdetect import detect, DetectorFactory

# Make language detection reproducible
DetectorFactory.seed = 42

project_root = Path(__file__).resolve().parent.parent
file_path = project_root / "data" / "processed" / "cleaned_articles.csv"

df = pd.read_csv(file_path, keep_default_na=False)

print("\n========== LANGUAGE AND SOURCE PROFILE ==========")

# 1. Compare original and Ukrainian text
original = df["text_original"].astype(str).str.strip()
ukrainian = df["text_ukrainian"].astype(str).str.strip()

same = (original == ukrainian).sum()
print("\nTEXT COMPARISON")
print("Identical original/Ukrainian records:", same)
print("Percentage identical:", round(same / len(df) * 100, 2), "%")

# 2. Detect languages in a sample of articles
print("\nLANGUAGE DETECTION")

sample = df[df["text_original"].str.len() > 100].sample(
    n=min(1000, len(df[df["text_original"].str.len() > 100])),
    random_state=42
)

languages = []

for article in sample["text_original"]:
    try:
        languages.append(detect(article[:3000]))
    except Exception:
        languages.append("unknown")

print(pd.Series(languages).value_counts())

# 3. Extract publisher domains from URLs
print("\nTOP 20 PUBLISHER DOMAINS")

def extract_domain(url):
    try:
        domain = urlparse(url).netloc.lower()
        return domain.removeprefix("www.")
    except Exception:
        return "unknown"

df["publisher_domain"] = df["link"].apply(extract_domain)

print(df["publisher_domain"].value_counts().head(20))

# 4. Investigate unusually long articles
print("\nLONGEST ARTICLES")

df["text_length"] = df["text_original"].str.len()

longest = df.nlargest(5, "text_length")

for _, row in longest.iterrows():
    print("\nLength:", row["text_length"])
    print("Date:", row["date"])
    print("Title:", row["title_original"][:200])
    print("URL:", row["link"])

# 5. Save source profile
source_counts = (
    df.groupby("publisher_domain")
    .size()
    .sort_values(ascending=False)
    .reset_index(name="article_count")
)

output_path = project_root / "data" / "processed" / "publisher_profile.csv"
source_counts.to_csv(output_path, index=False)

print("\nPublisher profile saved to:", output_path)
print("\n========== PROFILE COMPLETE ==========")