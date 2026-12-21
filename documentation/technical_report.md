1. Executive Summary

This project examines thematic structures, temporal patterns, and narrative characteristics in Ukrainian online news coverage related to the Russia–Ukraine war and European security between February 2022 and June 2025.

The study analyzes a corpus of 120,582 processed news articles using multilingual sentence embeddings, unsupervised clustering, temporal analysis, model-stability testing, and a preliminary manual narrative-extraction pilot.

The primary analysis identified eight provisional thematic clusters spanning military operations, civilian security, European diplomacy, international security, economic pressures, strategic messaging, domestic security, and energy infrastructure. These clusters provide an exploratory framework for examining how major themes are represented across the corpus over time.

A central methodological finding concerns the stability of secondary clustering. Although several thematic groups produced interpretable subclusters, their reproducibility varied. In particular, the C5 group demonstrated substantially greater clustering instability across repeated model runs than the other examined groups. Rather than applying additional tuning to force a more stable result, this instability was retained as a research finding and treated as a limitation on the interpretation of its subclusters.

Temporal analysis identified changes in the relative prevalence of thematic groups and selected statistical relationships between subcluster activity. These relationships were evaluated using time-adjusted and autocorrelation-robust methods. They are interpreted as associations rather than evidence of causation or coordinated activity.

Finally, a manual narrative-extraction pilot examined 12 articles across three thematic groups, producing 54 extracted claims. The pilot demonstrated a practical framework for distinguishing factual assertions, allegations, predictions, interpretations, opinions, and policy positions. Its small sample supports methodological exploration but not broad conclusions about narrative prevalence.

Overall, the project demonstrates an integrated analytical workflow for examining large-scale news coverage while explicitly evaluating uncertainty, source limitations, and model reliability. Its findings are exploratory and do not independently establish propaganda, disinformation, intent, or coordination.

---

2. Dataset and Source Composition

2.1 Dataset Overview

The study uses a large-scale news dataset covering February 24, 2022, through June 26, 2025. The original dataset contains 120,634 article records. Following data cleaning and preprocessing, 120,582 articles were retained for the primary full-corpus analysis.

The preprocessing workflow included removal of records with insufficient article text, standardization of text fields, and preparation of article content for semantic analysis. Original article text was preserved alongside processed text to support traceability and comparison.

| Dataset stage | Article records |
|---|---:|
| Original dataset | 120,634 |
| After initial cleaning | 120,617 |
| Final preprocessed corpus | 120,582 |

The final corpus spans approximately 40 months of coverage, providing a basis for examining changes in thematic prevalence over time.

2.2 Source Composition

The dataset is heavily concentrated in three Ukrainian media domains:

| Source | Article records |
|---|---:|
| pravda.com.ua | 85,228 |
| epravda.com.ua | 22,356 |
| eurointegration.com.ua | 12,394 |

Together, these sources account for approximately 99.5% of the original dataset.

This concentration is a significant methodological consideration. The corpus should be understood as a collection of predominantly Ukrainian media coverage, rather than a balanced representation of the international information environment.

Consequently, the findings describe thematic patterns within this particular source collection. They should not be generalized to all Ukrainian media, Russian media, European reporting, or international public discourse without additional comparative data.

---

3. Thematic Clustering and Semantic Structure

3.1 Embedding Methodology

To identify recurring thematic structures, article headlines and processed article text were transformed into numerical semantic representations using the multilingual Sentence Transformer model:

`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

Each article was represented by a 384-dimensional embedding vector. Embeddings were normalized before clustering and similarity analysis.

The full-corpus analysis used MiniBatch K-means clustering. Multiple candidate cluster counts were evaluated, including K=8, K=9, K=10, K=12, and K=15.

Among the tested configurations, K=8 produced the highest observed silhouette score of 0.0707 on a fixed evaluation sample of 3,000 articles.

This score indicates relatively limited separation between clusters. Accordingly, the eight-cluster solution is treated as a provisional thematic organization of the corpus rather than evidence of naturally discrete or objectively distinct categories.

3.2 Primary Cluster Distribution

The selected K=8 model assigned all 120,582 articles to eight thematic groups.

| Cluster | Articles | Approx. share |
|---|---:|---:|
| C0 | 24,072 | 20.0% |
| C1 | 9,803 | 8.1% |
| C2 | 18,445 | 15.3% |
| C3 | 9,126 | 7.6% |
| C4 | 12,117 | 10.0% |
| C5 | 23,283 | 19.3% |
| C6 | 13,204 | 10.9% |
| C7 | 10,532 | 8.7% |
| **Total** | **120,582** | **100%** |

3.3 Substantive Interpretation of Clusters

The clusters were interpreted through inspection of representative articles, cluster characteristics, and semantic relationships.

| Cluster | Provisional thematic interpretation |
|---|---|
| C0 | Military operations and battlefield reporting |
| C1 | Civilian casualties and regional attacks |
| C2 | European diplomacy and Ukraine integration |
| C3 | US foreign policy and international security |
| C4 | Economic and financial pressures |
| C5 | Strategic messaging, negotiations, and war policy |
| C6 | Domestic security and counterintelligence |
| C7 | Energy infrastructure and electricity disruptions |

These labels are analytical summaries rather than predefined categories supplied to the clustering algorithm.

The distribution suggests that military and strategic-policy coverage account for substantial portions of the corpus. Diplomatic, economic, domestic-security, civilian-impact, and energy-related reporting form additional thematic groupings.

### 3.4 Cluster Cohesion

Average within-cluster similarity was examined as an additional descriptive measure of thematic cohesion.

| Cluster | Average within-cluster similarity |
|---|---:|
| C1 | 0.8386 |
| C0 | 0.7661 |
| C5 | 0.7255 |
| C2 | 0.6610 |
| C6 | 0.6342 |
| C7 | 0.6010 |
| C4 | 0.5486 |
| C3 | 0.4687 |

C1 demonstrated the highest average within-cluster similarity, suggesting a comparatively cohesive semantic grouping. C0 and C5 also exhibited relatively strong internal similarity.

C3 demonstrated the lowest average similarity, indicating a broader and more heterogeneous thematic grouping. C4 also exhibited comparatively limited cohesion.

These measurements are descriptive and depend on the embedding representation and clustering configuration. They should not be interpreted as direct measures of thematic importance, accuracy, or analytical quality.

### 3.5 Interpretation and Limitations

The eight-cluster solution provides a useful high-level map of the corpus, allowing subsequent examination of selected thematic groups in greater detail.

However, the relatively low overall silhouette score indicates substantial semantic overlap between groups. Cluster membership should therefore be understood as a model-generated analytical assignment rather than a definitive classification of article subject matter.

The subsequent stability analysis examines whether selected thematic groupings produce reproducible secondary structures across repeated model runs.

---

4. Model Stability and Reproducibility

4.1 Rationale

Unsupervised clustering can produce different assignments depending on initialization and other model parameters. A thematic structure that appears meaningful in one run may not be consistently reproduced under alternative initializations.

To evaluate this uncertainty, secondary clustering experiments were conducted on three selected primary groups: C3, C4, and C5.

Each group was examined using K-means with three secondary clusters. Repeated model runs were compared using Adjusted Rand Index (ARI), article-level assignment agreement, and cluster-level thematic interpretation.

These measures provide complementary perspectives: ARI evaluates similarity between complete clustering solutions, while article-level agreement examines the consistency of individual assignments.

4.2 Comparative Stability Results

The three groups exhibited different levels of reproducibility.

| Primary group | Mean pairwise ARI | Mean article agreement |
|---|---:|---:|
| C3 | 0.5290 | 0.8285 |
| C4 | 0.5068 | 0.7081 |
| C5 | 0.2898 | 0.6412 |

C3 demonstrated the strongest overall agreement across the examined groups, although its secondary structure was not perfectly stable.

C4 exhibited moderate agreement, with meaningful variation in article assignments across runs.

C5 demonstrated substantially lower reproducibility. Its lower ARI indicates that the overall partitioning of articles into secondary groups changed considerably across repeated initializations.

4.3 Interpretation of Secondary Structures

Despite differences in stability, the secondary clusters provided useful provisional thematic distinctions.

**C3 — US Foreign Policy and International Security**

The secondary analysis identified three broad thematic areas:

- C3.0: International technology, economic security, and strategic competition.
- C3.1: US political transition and Ukraine policy.
- C3.2: Middle East security and US military involvement.

C3.0 and C3.1 exhibited relatively strong article-level agreement, while C3.2 was less consistent.

**C4 — Economic and Financial Pressures**

The secondary analysis identified:

- C4.0: Energy markets and Russia-related economic pressures.
- C4.1: Banking, monetary policy, and domestic economic governance.
- C4.2: International economic relations, trade, and Ukraine recovery.

The results suggest meaningful thematic differentiation, although the secondary groups were not consistently reproduced across all runs.

**C5 — Strategic Messaging, Negotiations, and War Policy**

The secondary analysis identified:

- C5.0: Sanctions and international economic pressure on Russia.
- C5.1: Ukraine's war policy and international strategic response.
- C5.2: Russian state, occupation, and information activity.

The thematic labels provide a provisional interpretation of the resulting groups. However, their reproducibility was considerably weaker than that of the corresponding C3 and C4 structures.

### 4.4 C5 Instability as an Analytical Finding

C5 presented the most significant stability limitation in the secondary clustering experiments.

Its mean pairwise ARI was 0.2898, compared with 0.5290 for C3 and 0.5068 for C4. Article-level agreement was also lower.

The three C5 subclusters differed substantially in assignment consistency. C5.0 demonstrated considerably stronger stability than C5.1 and C5.2.

Rather than continuing to tune the model until a more favorable partition emerged, the analysis retained this instability as a substantive methodological finding.

This decision reflects an important distinction between thematic interpretability and model reproducibility. A cluster may appear meaningful when its representative articles are inspected while still exhibiting considerable sensitivity to model initialization.

Consequently, the C5 subclusters are treated as exploratory thematic groupings rather than robustly established categories.

### 4.5 Methodological Considerations

The stability comparison should be interpreted with some caution. The experiments did not use identical initialization settings across every group: C3 and C4 used `n_init=3`, while C5 used `n_init=10`.

This difference limits the extent to which the numerical stability results can be treated as a perfectly controlled comparison.

Nevertheless, the observed variation provides an important indication that secondary thematic structures differ in reproducibility.

The results reinforce the need to evaluate clustering solutions using more than one model run and to report uncertainty alongside substantive interpretations.

---

5. Temporal Analysis and Relationships Between Themes

5.1 Temporal Distribution of Thematic Coverage

The full-corpus clustering assignments were examined across monthly intervals from February 2022 through June 2025.

Monthly cluster prevalence was calculated to examine how the relative distribution of thematic coverage changed over the observation period.

The analysis identified different periods of elevated activity across the eight primary thematic groups.

Notable monthly peaks included:

| Cluster | Peak month | Share of cluster's articles in peak month |
|---|---|---:|
| C0 | January 2025 | 23.63% |
| C1 | February 2022 | 14.30% |
| C2 | February 2025 | 19.74% |
| C3 | April 2025 | 18.24% |
| C4 | October 2024 | 14.15% |
| C5 | March 2022 | 33.28% |
| C6 | September 2023 | 13.45% |
| C7 | February 2022 | 12.33% |

These figures represent the proportion of each cluster's total articles published during its peak month, rather than the cluster's share of all articles published in that month.

The early peak observed in C1 and C7 requires particular caution because February 2022 contains only a partial month of coverage within the dataset.

C5 exhibited a particularly pronounced concentration in March 2022, reflecting substantial early-war coverage associated with strategic responses, geopolitical positioning, and broader war-policy developments.

5.2 Relationships Between Selected Thematic Groups

Further analysis examined relationships between secondary thematic groups within C3 and C4.

The objective was to determine whether changes in the prevalence of selected themes exhibited meaningful temporal associations.

Because monthly article counts can be influenced by overall publication volume, the analysis incorporated statistical adjustments rather than relying exclusively on raw correlations.

The analysis considered:

- Log-transformed monthly article counts.
- Adjustment for time and overall corpus volume.
- Linear detrending to examine relationships after removing broader temporal trends.
- Newey-West heteroskedasticity and autocorrelation-consistent standard errors.
- Holm correction for multiple comparisons.

The analysis used 41 monthly observations and a maximum HAC lag of three.

5.3 Adjusted Statistical Relationships

After adjustment for time and corpus volume, the C3.1–C4.2 relationship remained statistically significant following Holm correction.

| Relationship | Partial correlation | Regression coefficient | Adjusted p-value |
|---|---:|---:|---:|
| C3.1–C4.2 | -0.4693 | -0.4704 | 0.0364 |

The negative association indicates that higher relative activity in one thematic series was associated with lower activity in the other after the specified adjustments.

A separate detrended analysis identified a significant relationship between C3.1 and C4.1.

| Relationship | Detrended correlation | Regression coefficient | Adjusted p-value |
|---|---:|---:|---:|
| C3.1–C4.1 | -0.4245 | -0.2504 | 0.0339 |

These results suggest that selected thematic relationships persist under alternative temporal adjustments. However, they should be treated as exploratory statistical associations rather than evidence of direct interaction between the underlying themes.

### 5.4 Interpretation and Limitations

The temporal analysis provides evidence that thematic attention within the corpus was not evenly distributed across the observation period.

However, several considerations limit interpretation.

First, the dataset reflects publication activity from a concentrated group of Ukrainian media sources. Changes in thematic prevalence may therefore reflect editorial priorities, major news events, or changes in publication behavior.

Second, the analysis uses monthly observations over a relatively limited period. Statistical significance does not eliminate uncertainty associated with the number of observations or model specification.

Third, cluster shares are compositional: increases in the relative share of one cluster can mechanically correspond to decreases in the relative shares of others. This complicates the interpretation of negative associations.

Finally, temporal association does not establish causation, influence, coordination, or shared intent.

The findings are therefore best understood as exploratory evidence of changing thematic relationships within the observed news corpus.

---

6. Manual Narrative Extraction Pilot

6.1 Purpose and Design

To complement computational clustering, a preliminary manual narrative-extraction pilot was conducted across three selected secondary thematic groups:

- C3.0 — International technology and economic security.
- C3.1 — US political transition and Ukraine policy.
- C5.0 — Sanctions and international economic pressure on Russia.

The pilot examined 12 articles, with four articles selected from each group. Selection was distributed across the 2022–2025 observation period, with one article per year in each group.

The objective was to develop a structured method for identifying recurring claims, narrative candidates, attribution patterns, and publication framing.

6.2 Extraction Framework

A two-level extraction framework was developed.

**Article-level extraction** recorded:

- Article identification and publication date.
- Central topic and article type.
- Relevant actors.
- Overall framing and source stance.
- Candidate narratives.
- Extraction confidence.

**Claim-level extraction** recorded:

- Claim identification and article association.
- Claim text and claim type.
- Attributed actor and attribution type.
- Supporting evidence reference.
- Publication treatment and framing.
- Extraction confidence.

Claims were classified into six categories:

1. Factual assertion.
2. Allegation.
3. Prediction.
4. Interpretation.
5. Opinion.
6. Policy position.

A key methodological distinction was maintained between attribution and publication stance. The presence of a quotation or attributed claim in an article was not automatically interpreted as endorsement by the publisher.

6.3 Pilot Results

The completed pilot contained 12 article-level records and 54 extracted claims.

| Pilot group | Articles | Extracted claims |
|---|---:|---:|
| C3.0 | 4 | 21 |
| C3.1 | 4 | 15 |
| C5.0 | 4 | 18 |
| **Total** | **12** | **54** |

Validation confirmed:

- 12 unique article identifiers.
- 54 unique claim identifiers.
- No missing required article-level fields.
- No missing required claim-level fields.
- No claims without a corresponding article record.

This validation establishes structural completeness of the pilot dataset. It does not independently establish the accuracy or consistency of every interpretive judgment.

6.4 Preliminary Qualitative Observations

The manual review produced several preliminary observations.

C3.0 — International Technology and Economic Security**

The four articles demonstrated topical relationships involving technology, economic security, and strategic competition. However, the extracted material did not establish a sufficiently consistent recurring narrative across the small sample.

C3.1 — US Political Transition and Ukraine Policy**

The articles exhibited a recurring broad frame involving international security relationships and Ukraine policy. However, no single recurring claim was established across the sample.

C5.0 — Sanctions and International Economic Pressure on Russia**

The sample suggested a recurring broad frame in which economic and energy instruments function as sources of geopolitical pressure or leverage involving Russia.

However, the articles did not establish one clearly recurring claim across the sample. One article also provided a counterexample through its focus on domestic fiscal policy.

These observations are preliminary qualitative interpretations, not statistically established findings.

6.5 Recurrence Screening

A minimum threshold of three distinct articles was established for screening potentially recurring claims or narrative elements.

This threshold serves as a practical screening rule for the pilot. It is not a statistical significance threshold and does not establish coordination, common authorship, or deliberate narrative dissemination.

The pilot distinguishes between a recurring specific claim and a broader recurring frame. This distinction is important because articles can share an interpretive framework without repeating the same factual assertion.

### 6.6 Limitations

The pilot is intentionally small and exploratory.

Four articles per group are insufficient to establish the prevalence of a narrative across the full corpus or to draw general conclusions about an outlet's editorial strategy.

Manual extraction also involves interpretive judgment. Although a structured codebook and validation checks were used, the pilot did not establish inter-coder reliability.

Accordingly, the results demonstrate the feasibility of a structured extraction workflow rather than a validated automated narrative-detection system.