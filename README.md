Narrative Intelligence Platform

An independent research platform for studying how news coverage of the Russia–Ukraine war and European security is organized, how it changes over time, and what recurring claims and frames it contains. It uses multilingual natural language processing (NLP), unsupervised machine learning, temporal analysis, and structured narrative extraction.

- In one sentence: the platform groups more than 120,000 news articles by what they are about, tracks how those groups rise and fall over time, and gives analysts a structured way to read selected articles for recurring claims and framing.

Project Overview
This project develops an analytical workflow for examining how news coverage falls into recurring thematic clusters, how those clusters evolve over time, and how selected article groups express recurring claims and narrative frames. It combines large-scale text processing with human-reviewed interpretation to explore patterns in a corpus of more than 120,000 news articles published between February 2022 and June 2025.

What this tool is not: it does not automatically determine whether content is propaganda, disinformation, coordinated messaging, or factually accurate. Those judgments require human analysis and outside evidence.

Key Terms
Embedding: a list of numbers (here, 384 of them) that represents the meaning of an article. Articles with similar meaning get similar numbers, so they can be compared by topic rather than by exact keywords.
Cosine similarity: a score for how close two articles are in meaning.
Clustering (K-means / MiniBatch K-means): an algorithm that sorts articles into a chosen number (K) of groups based on how similar their embeddings are. MiniBatch K-means is a faster version suited to large datasets.
Silhouette score: a measure of how cleanly separated the clusters are. Scores near zero mean the groups overlap heavily. This is common for news, where one article often covers several topics.
Cluster stability: whether articles land in the same group when the algorithm is rerun with different random starting points.
Detrending and multiple-testing adjustment: statistical safeguards that reduce the chance of mistaking a general trend, or a chance pattern among many comparisons, for a real relationship.

Dataset

The project uses the News dataset about Ukraine, obtained from Figshare.

Coverage: February 24, 2022 – June 26, 2025
Original records: 120,634
Cleaned records: 120,617 (duplicate URLs and incomplete records removed)
Preprocessed records retained: 120,582

Important caveat about sources: the corpus is heavily concentrated in three Ukrainian media outlets (Ukrainska Pravda, Ekonomichna Pravda, and European Pravda, about 99.5% of articles), and nearly all of the text is in Ukrainian. It should therefore be understood as a Ukrainian-source-centered collection, not a balanced sample of international media coverage. Findings describe Ukrainian media coverage, not Russian, Western, or cross-ecosystem information environments.

Full article text is not redistributed with this repository. Refer to the original dataset source for access and licensing information.

Dataset: https://figshare.com/articles/dataset/News_dataset_about_Ukraine/29020670/3

Methodology
1. Text preprocessing and embeddings

Article text is cleaned (recurring formatting labels removed, whitespace standardized) while preserving the original text and relevant metadata. Each article is then converted into a numerical representation of its meaning using:

sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2

The resulting embeddings contain 384 dimensions and are normalized before clustering.

2. Primary thematic clustering

MiniBatch K-means was evaluated across several candidate cluster counts. Eight clusters were selected as a provisional working structure based on comparative evaluation.

The resulting thematic groups cover:

Military operations and battlefield reporting
Civilian casualties and regional attacks
European diplomacy and Ukraine integration
US foreign policy and international security
Economic and financial pressures
Strategic messaging, negotiations, and war policy
Domestic security and counterintelligence
Energy infrastructure and electricity disruptions

These labels are interpretive summaries of cluster contents written by a human reviewer. They are not predefined or objectively verified categories.

3. Cluster stability and secondary analysis

Selected clusters were examined more closely through secondary clustering (re-clustering the articles inside a single cluster to see what sub-themes it contains) and repeated model runs (rerunning the algorithm with different random starting points to see whether articles keep the same assignment).

The analysis identified meaningful differences in stability across thematic groups. In particular, the strategic messaging and war-policy cluster exhibited comparatively high assignment instability, meaning many of its articles moved between groups from one run to the next.

This instability is retained as a methodological finding rather than addressed through repeated model tuning. Tuning could make the groups look cleaner without making them more accurate, and the instability itself says something about how blurry the boundaries of this topic are.

4. Temporal analysis

Monthly cluster prevalence (each cluster's share of coverage per month) was examined across the observation period. Statistical analysis included correlation, regression, detrending, and multiple-testing adjustment.

Temporal relationships are interpreted cautiously. Correlation does not establish causation, and changes in cluster shares may reflect compositional effects (one topic's share rises simply because another's falls) or changes in overall publication volume.

5. Structured narrative extraction

Clustering shows what articles are about, but not how they frame it. To address framing, a small manual-validation pilot examined 12 articles across three selected thematic groups, using a codebook (see documentation/narrative_extraction_codebook.md).

The extraction framework distinguishes article-level framing (the overall angle of an article) from individual claims (specific assertions within it), and records:

Claim content and type
Attributed actors (who is said to have made or done something)
Attribution type (how the claim is sourced)
Evidence references
Publication treatment (for example, whether the outlet reports a claim neutrally, endorses it, or disputes it)
Framing and confidence

A minimum of three distinct articles is used as a preliminary recurrence-screening threshold for a claim. This is a practical screening rule, not proof of statistical significance or coordination.

Preliminary Research Findings
The corpus contains distinguishable thematic structures related to military activity, diplomacy, economic pressure, domestic security, and energy infrastructure.
The thematic clusters exhibit different levels of semantic cohesion (how tightly their articles resemble each other) and assignment stability.
Some secondary clusters show recognizable temporal shifts in their relative composition.
The C5 strategic messaging and war-policy cluster demonstrates substantial instability across repeated clustering runs, highlighting the sensitivity of unsupervised thematic classification.
The manual extraction pilot suggests that recurring broad frames may exist without a single recurring claim appearing consistently across articles.

These findings are exploratory and should not be interpreted as evidence of coordinated information operations or deliberate disinformation. Articles can look very similar because they cover the same kind of event (for example, shelling or casualties) in the same journalistic style, not because anyone coordinated them.

Interactive Dashboard

The project includes a Streamlit dashboard with four views:

Overview
Similarity Explorer
Article Explorer
Timeline

The current dashboard is based on a 500-article exploratory sample and should be interpreted separately from the full-corpus clustering results described above.

Technology Stack
Python
pandas and NumPy
Sentence Transformers
scikit-learn
SciPy
statsmodels
Streamlit
Plotly and Matplotlib
joblib
Repository Structure
text
narrative-intelligence-platform/
├── dashboard/
│   └── app.py
├── documentation/
│   └── narrative_extraction_codebook.md
├── src/
│   └── analytical scripts
├── data/
│   ├── raw/          # Local data; not included in Git
│   ├── processed/    # Local outputs; not included in Git
│   └── evaluation/   # Local evaluation data; not included in Git
├── tests/
├── requirements.txt
├── .gitignore
└── README.md
Reproducibility

Create and activate a Python virtual environment:

bash
python -m venv .venv
source .venv/bin/activate

Install dependencies:

bash
pip install -r requirements.txt

The original dataset and locally generated processing artifacts are not included in this repository. The analysis scripts may require those files to be downloaded or generated before execution.

Research Limitations

The dataset is heavily concentrated in Ukrainian news sources.

Semantic clustering is exploratory and depends on model and parameter choices.

Silhouette scores are relatively low, indicating that thematic boundaries are not uniformly distinct.

Cluster stability varies substantially across groups.

Temporal analysis is based on a limited number of monthly observations and does not establish causal relationships.

The narrative extraction pilot is small and manually reviewed.

Narrative recurrence does not independently establish intent, coordination, propaganda, or disinformation.

Project Purpose
This project demonstrates an end-to-end analytical workflow for examining large-scale news environments, identifying thematic patterns, evaluating model uncertainty, and structuring qualitative narrative analysis.

Its central objective is not to produce definitive classifications, but to make complex information environments more systematically inspectable, interpretable, and open to critical evaluation.