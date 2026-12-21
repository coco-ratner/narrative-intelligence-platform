# Narrative Extraction Codebook v1.0

**Project:** Information Warfare & Narrative Analysis Platform
**Pilot corpus:** 300 articles
**Initial test batch:** 12 articles
**Pilot groups:** C3.0, C3.1, C5.0

## 1. Analytical objective

Identify recurring claims, actors, and framing patterns across articles. Determine whether semantic topic clusters contain identifiable recurring narratives, rather than assuming that clustering itself establishes narrative coherence.

The analysis distinguishes:
- Topic similarity
- Recurring factual or interpretive claims
- Recurring framing patterns
- Narrative structures
- Evidence of coordinated activity (which requires separate investigation)

## 2. Unit of analysis

### Level A: Article-level extraction

One record per article.

| Field | Definition |
|---|---|
| article_id | Unique article identifier |
| date | Publication date |
| source_url | Original article URL |
| pilot_group | Original semantic subcluster |
| central_topic | Main subject of the article |
| article_type | News report, interview, opinion, roundup, analysis, announcement, or unclear |
| actors | Main people, states, institutions, and organizations |
| overall_frame | Main interpretive angle |
| source_stance | Publication's apparent stance, or unclear |
| narrative_candidate | Candidate recurring narrative, if identifiable |
| extraction_confidence | High, medium, or low |

### Level B: Claim-level extraction

One record per distinct claim within an article.

| Field | Definition |
|---|---|
| claim_id | Unique claim identifier |
| article_id | Parent article |
| claim_text | Concise statement of the assertion |
| claim_type | Factual assertion, allegation, prediction, interpretation, opinion, or policy position |
| attributed_actor | Person or institution making the claim |
| attribution_type | Direct quotation, indirect attribution, institutional statement, journalist narration, or unclear |
| evidence_reference | Supporting information actually provided in the article |
| publication_treatment | Endorsed, neutrally reported, challenged, or unclear |
| framing | How the claim is presented |
| confidence | High, medium, or low |

## 3. Operational definitions

**Actor:** A named person, government, state, institution, company, organization, or other identifiable entity.

**Claim:** A specific proposition that could be examined independently. Separate distinct assertions rather than combining several claims into one sentence.

**Attribution:** The person or source responsible for making the assertion. Do not confuse the quoted speaker with the journalist or publisher.

**Frame:** The interpretive angle that gives an event or claim meaning. Examples include economic pressure, security threat, diplomatic uncertainty, institutional failure, or political leverage.

**Publication stance:** The degree to which the article itself appears to endorse, neutrally report, or challenge a claim. A quotation alone does not establish endorsement.

**Narrative:** A recurring pattern of claims, actors, and framing that creates a recognizable interpretation of an issue across multiple articles.

**Evidence:** Information supplied in the article that supports, contextualizes, or challenges a claim. An attributed allegation is not automatically independently verified evidence.

## 4. Claim classification

Use the following categories:

- Factual assertion: A statement about something that happened or exists.
- Allegation: An assertion of wrongdoing, manipulation, responsibility, or misconduct.
- Prediction: A statement about what may happen.
- Interpretation: An explanation of the meaning or significance of events.
- Opinion: A subjective judgment.
- Policy position: A stated preference, demand, proposal, or justification for action.

## 5. Attribution and publication stance rules

1. Record the original speaker whenever identifiable.
2. Distinguish direct quotation from indirect reporting.
3. Preserve uncertainty and qualifying language.
4. Do not convert an allegation into an established fact.
5. Do not infer publication endorsement merely because a claim appears in an article.
6. Use "unclear" when the article does not provide sufficient evidence to determine stance.

## 6. Narrative recurrence criteria

A candidate narrative must appear in at least **three distinct articles** to pass the initial recurrence screen.

However, shared subject matter alone is insufficient.

Assess recurrence at three separate levels:

- Topic recurrence: Articles discuss the same broad subject.
- Claim recurrence: Articles repeat or independently report substantially the same factual or interpretive proposition.
- Frame recurrence: Articles repeatedly present different events through a recognizable interpretive lens.

A candidate narrative should have:
- A recognizable recurring claim or frame.
- Identifiable actors or actor relationships where applicable.
- Evidence in at least three distinct articles.
- Sufficient consistency to distinguish it from general topic similarity.

Record the exact supporting article IDs and the evidence for each match.

Three articles is a screening threshold, not proof of statistical significance, coordination, or deliberate influence activity.

## 7. Special article handling

**Roundups:** Extract separate claims for separate news items. Mark the article as a composite source.

**Interviews:** Attribute statements to the interviewee unless the article independently establishes them.

**Opinion articles:** Distinguish the author's argument from externally attributed claims.

**Repeated paragraphs:** Do not count repeated text within one article as independent recurrence.

**Ambiguous articles:** Preserve uncertainty rather than forcing classification.

**Out-of-cluster articles:** Do not assume that an article must fit the narrative suggested by its assigned cluster.

## 8. Confidence scale

- High: Explicitly stated, clearly attributed, and directly supported by article text.
- Medium: Supported by context, but attribution or interpretation is somewhat ambiguous.
- Low: Requires substantial inference or depends on incomplete or ambiguous text.

Confidence refers to extraction certainty, not the truth of the underlying claim.

## 9. Final analytical outcomes

Each pilot group receives one of the following assessments:

- Coherent recurring narrative identified.
- Recurring framing identified, but no single recurring claim.
- Topically coherent, but no recurring narrative identified.
- Heterogeneous or insufficient evidence.
- Inconclusive; requires additional sampling.

## 10. Methodological boundaries

This extraction process does not establish:
- Whether a claim is true or false without independent verification.
- Whether an outlet intentionally promotes a claim.
- Whether multiple outlets coordinated their coverage.
- Whether a narrative constitutes propaganda or disinformation.

Those questions require separate evidence and validation.

**Version:** 1.0
**Status:** Initial pilot codebook; subject to revision following the 12-article validation exercise.
