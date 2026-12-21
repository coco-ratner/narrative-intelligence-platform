
flowchart TD
    A["News Dataset<br/>120,634 original records<br/>February 2022 – June 2025"]
    B["Data Cleaning and Preprocessing<br/>120,582 retained articles"]
    C["Text Preparation<br/>Headlines + processed article text"]
    D["Multilingual Sentence Embeddings<br/>paraphrase-multilingual-MiniLM-L12-v2<br/>384-dimensional vectors"]
    E["Full-Corpus Semantic Analysis<br/>MiniBatch K-means<br/>8 provisional clusters"]

    F["Cluster Interpretation<br/>Representative articles<br/>Cohesion and silhouette evaluation"]
    G["Secondary Clustering<br/>C3, C4, C5<br/>Three subclusters per group"]
    H["Stability Evaluation<br/>Repeated model runs<br/>ARI and article-level agreement"]
    I["Temporal Analysis<br/>Monthly thematic distributions<br/>Adjusted statistical relationships"]
    J["Manual Narrative Extraction Pilot<br/>12 articles<br/>54 extracted claims"]

    K["Research Outputs"]
    L["Interactive Streamlit Dashboard<br/>Initial 500-article prototype<br/>9 exploratory clusters"]
    M["Technical Research Report<br/>Findings, limitations,<br/>and methodological evaluation"]

    A --> B --> C --> D --> E
    E --> F
    F --> G --> H
    E --> I
    G --> J
    H --> K
    I --> K
    J --> K
    K --> M
    F --> L

    classDef data fill:#e8eef8,stroke:#5276a5,color:#172b4d
    classDef analysis fill:#e8f3ed,stroke:#54866a,color:#193b29
    classDef evaluation fill:#fff2dc,stroke:#b58b45,color:#513b17
    classDef output fill:#eee9f7,stroke:#8066a8,color:#33244d

    class A,B,C data
    class D,E,F,G analysis
    class H,I,J evaluation
    class K,L,M output
