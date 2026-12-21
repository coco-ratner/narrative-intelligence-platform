
import os
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Narrative Intelligence Platform",
    page_icon="🔎",
    layout="wide"
)

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_DIR, "data", "processed")

ARTICLE_FILE = os.path.join(DATA_DIR, "clustered_articles.csv")
SIMILARITY_FILE = os.path.join(
    DATA_DIR, "cluster_centroid_similarity.csv"
)
OVERLAP_FILE = os.path.join(
    DATA_DIR, "cluster_overlap_summary.csv"
)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():

    articles = pd.read_csv(ARTICLE_FILE)

    similarity = pd.read_csv(
        SIMILARITY_FILE,
        index_col=0
    )

    overlap = pd.read_csv(OVERLAP_FILE)

    articles["date"] = pd.to_datetime(
        articles["date"],
        errors="coerce",
        dayfirst=True
    )

    articles["cluster"] = articles["cluster"].astype(int)

    articles["title_original"] = (
        articles["title_original"].fillna("")
    )

    return articles, similarity, overlap


articles, similarity, overlap = load_data()


# --------------------------------------------------
# 3. SIDEBAR
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select section",
    [
        "Overview",
        "Similarity Explorer",
        "Article Explorer",
        "Timeline"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Research scope: Russia-Ukraine War and European Security"
)

st.sidebar.caption(
    "Historical dataset: 2022–2025"
)


# --------------------------------------------------
# 4. HEADER
# --------------------------------------------------

st.title("Narrative Intelligence Platform")

st.caption(
    "Semantic analysis of Ukrainian media coverage "
    "of the Russia-Ukraine war and European security."
)

st.divider()


# --------------------------------------------------
# 5. OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.header("Research Overview")

    total_articles = len(articles)
    total_clusters = articles["cluster"].nunique()

    first_date = articles["date"].min()
    last_date = articles["date"].max()

    col1, col2, col3 = st.columns(3)

    col1.metric("Articles analyzed", f"{total_articles:,}")
    col2.metric("Initial clusters", total_clusters)

    if pd.notna(first_date) and pd.notna(last_date):
        date_range = (
            f"{first_date:%Y-%m-%d} to {last_date:%Y-%m-%d}"
        )
    else:
        date_range = "Unavailable"

    col3.metric("Date coverage", date_range)

    st.divider()

    st.subheader("Cluster Distribution")

    cluster_counts = (
        articles["cluster"]
        .value_counts()
        .sort_index()
        .rename_axis("Cluster")
        .reset_index(name="Articles")
    )

    fig = px.bar(
        cluster_counts,
        x="Cluster",
        y="Articles",
        text="Articles",
        title="Number of Articles per Cluster"
    )

    fig.update_layout(
        xaxis_title="Cluster",
        yaxis_title="Number of Articles",
        showlegend=False
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cluster Summary")

    st.dataframe(
        cluster_counts,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "This initial dashboard analyzes a 500-article sample, "
        "not the entire 120,582-article processed corpus."
    )


# --------------------------------------------------
# 6. SIMILARITY EXPLORER
# --------------------------------------------------

elif page == "Similarity Explorer":

    st.header("Cluster Similarity Explorer")

    st.write(
        "Explore semantic relationships between the nine "
        "initial clusters using cosine similarity between "
        "their centroid embeddings."
    )

    fig = px.imshow(
        similarity.values,
        x=similarity.columns,
        y=similarity.index,
        color_continuous_scale="YlOrRd",
        zmin=0,
        zmax=1,
        text_auto=".2f",
        aspect="auto"
    )

    fig.update_layout(
        title="Cluster Centroid Similarity Matrix",
        xaxis_title="Cluster",
        yaxis_title="Cluster",
        height=650
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Strongest Inter-Cluster Relationships")

    top_pairs = overlap.sort_values(
        "mean_similarity",
        ascending=False
    )

    st.dataframe(
        top_pairs,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Centroid similarity and mean article-pair similarity "
        "measure different aspects of semantic resemblance."
    )


# --------------------------------------------------
# 7. ARTICLE EXPLORER
# --------------------------------------------------

elif page == "Article Explorer":

    st.header("Article Explorer")

    st.write(
        "Search and inspect individual articles assigned "
        "to the initial semantic clusters."
    )

    available_clusters = sorted(
        articles["cluster"].unique()
    )

    selected_cluster = st.selectbox(
        "Select a cluster",
        ["All clusters"] + available_clusters
    )

    search_term = st.text_input(
        "Search article headlines",
        placeholder="Enter a keyword or phrase..."
    )

    filtered = articles.copy()

    if selected_cluster != "All clusters":
        filtered = filtered[
            filtered["cluster"] == selected_cluster
        ]

    if search_term:
        filtered = filtered[
            filtered["title_original"].str.contains(
                search_term,
                case=False,
                na=False
            )
        ]

    st.write(f"**Articles found: {len(filtered)}**")

    display_columns = [
        "date",
        "cluster",
        "title_original",
        "link"
    ]

    st.dataframe(
        filtered[display_columns].sort_values(
            "date",
            ascending=False
        ),
        use_container_width=True,
        hide_index=True,
        column_config={
            "link": st.column_config.LinkColumn(
                "Source article",
                display_text="Open source"
            )
        }
    )

    st.divider()

    st.subheader("Article Details")

    if len(filtered) > 0:

        selected_title = st.selectbox(
            "Choose an article",
            filtered["title_original"].tolist()
        )

        selected_article = filtered[
            filtered["title_original"] == selected_title
        ].iloc[0]

        st.markdown(f"**Headline:** {selected_article['title_original']}")
        st.write(f"**Cluster:** {selected_article['cluster']}")
        st.write(f"**Date:** {selected_article['date']}")

        st.link_button(
            "Open original article",
            selected_article["link"]
        )

    else:
        st.warning("No articles match your search.")


# --------------------------------------------------
# 8. TIMELINE
# --------------------------------------------------

elif page == "Timeline":

    st.header("Narrative Coverage Timeline")

    st.write(
        "Explore how the volume of articles assigned to "
        "different clusters changes over time."
    )

    timeline_data = articles.dropna(
        subset=["date"]
    ).copy()

    timeline_data["month"] = (
        timeline_data["date"].dt.to_period("M").astype(str)
    )

    timeline = (
        timeline_data.groupby(
            ["month", "cluster"]
        )
        .size()
        .reset_index(name="Articles")
    )

    fig = px.line(
        timeline,
        x="month",
        y="Articles",
        color="cluster",
        markers=True,
        title="Monthly Article Volume by Cluster"
    )

    fig.update_layout(
        xaxis_title="Month",
        yaxis_title="Number of Articles",
        hovermode="x unified"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "This chart represents the sampled articles, "
        "not the complete historical media corpus."
    )


# --------------------------------------------------
# 9. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Narrative Intelligence Platform | Prototype v0.1 | "
    "Exploratory research — not an automated determination "
    "of propaganda, disinformation, or coordination."
)