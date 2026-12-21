
import pandas as pd
from pathlib import Path

INPUT = Path(
    "data/evaluation/narrative_pilot/narrative_pilot_300.csv"
)

OUTPUT = Path(
    "data/evaluation/narrative_pilot/narrative_extraction_test_12.csv"
)

SEED = 20261220

df = pd.read_csv(INPUT)

selected = (
    df.groupby(["pilot_group", "year"], group_keys=False)
    .sample(n=1, random_state=SEED)
    .copy()
)

columns = [
    "pilot_group",
    "date",
    "year",
    "link",
    "title_original",
    "text_original",
    "analysis_text",
    "category",
    "article_agreement_recalculated",
    "stable_all_four_alternatives",
]

selected = selected[columns].sort_values(
    ["pilot_group", "year"]
)

if len(selected) != 12:
    raise ValueError("Expected exactly 12 articles.")

if selected["link"].nunique() != 12:
    raise ValueError("Duplicate articles detected.")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

selected.to_csv(
    OUTPUT,
    index=False,
    encoding="utf-8-sig",
)

print("Extraction test batch created.")
print(f"Articles: {len(selected)}")
print("\nDistribution:")
print(selected.groupby(["pilot_group", "year"]).size())
print(f"\nOutput: {OUTPUT}")
