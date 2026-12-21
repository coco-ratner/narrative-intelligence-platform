
from pathlib import Path
import pandas as pd

# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR
    / "data/evaluation/narrative_pilot/narrative_extraction_test_12.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data/evaluation/narrative_pilot/manual_validation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# LOAD AND VALIDATE SOURCE DATA
# --------------------------------------------------

articles = pd.read_csv(INPUT_FILE)

required_columns = [
    "pilot_group",
    "date",
    "year",
    "link",
    "title_original",
    "text_original",
]

missing = [
    col for col in required_columns
    if col not in articles.columns
]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

if len(articles) != 12:
    raise ValueError(
        f"Expected 12 articles, found {len(articles)}"
    )

if articles["link"].nunique() != 12:
    raise ValueError("Article URLs are not unique.")

# Stable article identifiers
articles = articles.reset_index(drop=True)
articles.insert(
    0,
    "article_id",
    [f"A{i:03d}" for i in range(1, 13)]
)

# --------------------------------------------------
# ARTICLE-LEVEL TEMPLATE
# --------------------------------------------------

article_columns = [
    "article_id",
    "date",
    "year",
    "pilot_group",
    "link",
    "title_original",
    "text_original",
    "article_type",
    "central_topic",
    "actors",
    "overall_frame",
    "source_stance",
    "narrative_candidate",
    "narrative_assessment",
    "extraction_confidence",
    "review_notes",
]

# Start with the source columns that actually exist
article_template = articles[
    [
        "article_id",
        "date",
        "year",
        "pilot_group",
        "link",
        "title_original",
        "text_original",
    ]
].copy()

# Add empty analytical fields
for col in [
    "article_type",
    "central_topic",
    "actors",
    "overall_frame",
    "source_stance",
    "narrative_candidate",
    "narrative_assessment",
    "extraction_confidence",
    "review_notes",
]:
    article_template[col] = ""

# Arrange columns in the intended order
article_template = article_template[article_columns]

article_file = OUTPUT_DIR / "article_level_extraction.csv"

article_template.to_csv(
    article_file,
    index=False,
    encoding="utf-8-sig",
)

# --------------------------------------------------
# CLAIM-LEVEL TEMPLATE
# --------------------------------------------------

claim_columns = [
    "claim_id",
    "article_id",
    "claim_sequence",
    "claim_text",
    "claim_type",
    "attributed_actor",
    "attribution_type",
    "evidence_reference",
    "publication_treatment",
    "frame",
    "confidence",
    "notes",
]

claim_template = pd.DataFrame(columns=claim_columns)

claim_file = OUTPUT_DIR / "claim_level_extraction.csv"

claim_template.to_csv(
    claim_file,
    index=False,
    encoding="utf-8-sig",
)

# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

check = pd.read_csv(article_file)

assert len(check) == 12
assert check["article_id"].nunique() == 12
assert check["link"].nunique() == 12

print("=" * 60)
print("MANUAL EXTRACTION TEMPLATES CREATED")
print("=" * 60)

print(f"Articles: {len(check)}")
print(f"Unique article IDs: {check['article_id'].nunique()}")
print(f"Unique URLs: {check['link'].nunique()}")

print("\nArticles per group:")
print(check.groupby("pilot_group").size())

print("\nOutput files:")
print(article_file)
print(claim_file)

print("\nValidation successful.")
