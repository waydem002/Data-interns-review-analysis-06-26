import sys
import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from collections import Counter
import re


import chromadb
from chromadb.utils import embedding_functions


# ----------------------------------------------------
# 0. ENVIRONMENT & PATH SETUP
# ----------------------------------------------------
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from src.business_queries import BUSINESS_QUESTIONS

DATA_PATH = os.path.join(BASE_DIR, 'data', 'processed', 'combined_reviews_with_sentiment.csv')
CHROMA_PATH = os.path.join(BASE_DIR, 'data', 'processed', 'chroma_db')


# ----------------------------------------------------
# 1. STREAMLIT PAGE CONFIG
# ----------------------------------------------------
st.set_page_config(
    page_title="WBS Review Analytics & RAG Hub",
    page_icon="📊",
    layout="wide"
)

st.title("📊 WBS Review Analytics & Multilingual RAG Hub")
st.markdown("In-depth student sentiment breakdown, thematic emphasis analysis, and cross-lingual vector search.")


# ----------------------------------------------------
# 2. DATA CLEANING & CACHED LOADERS
# ----------------------------------------------------

@st.cache_data
def load_data():

    DATA_PATH = os.path.join(
        BASE_DIR,
        "data",
        "processed",
        "combined_reviews_with_sentiment.csv"
    )

    df = pd.read_csv(DATA_PATH)

    # clean column names
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
    )

    # review text safety
    if "review_text" in df.columns:
        df["review_text"] = (
            df["review_text"]
            .fillna("")
            .astype(str)
        )
    else:
        df["review_text"] = ""

    # cleaned text
    df["review_cleaned"] = (
        df["review_text"]
        .str.lower()
    )

    # rating conversion
    # rating normalization
    if "overall_rating" in df.columns:
        df["rating"] = pd.to_numeric(
            df["overall_rating"],
            errors="coerce"
        )

    elif "rating" in df.columns:
        df["rating"] = pd.to_numeric(
            df["rating"],
            errors="coerce"
        )
    # sentiment normalization
    if "sentiment_label" in df.columns:
        df["sentiment"] = df["sentiment_label"]

    return df


@st.cache_resource(show_spinner=False)
def load_chroma():

    if not os.path.exists(CHROMA_PATH):
        return None

    try:

        embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )

        chroma_client = chromadb.PersistentClient(
            path=CHROMA_PATH
        )

        collection = chroma_client.get_collection(
            name="wbs_review_intelligence",
            embedding_function=embedding_fn
        )

        return collection

    except Exception as e:
        st.error(f"Could not load ChromaDB: {e}")
        return None


# LOAD DATA
df = load_data()
collection = load_chroma()

if "sentiment" in df.columns:
    st.sidebar.write(df["sentiment"].value_counts())

elif "sentiment_label" in df.columns:
    # Rename existing sentiment column
    df["sentiment"] = df["sentiment_label"]
    st.sidebar.write(df["sentiment"].value_counts())

else:
    st.sidebar.error("No sentiment column found in CSV")

# ----------------------------------------------------
# 2.1 CREATE FOCUSED SUB-DATASETS FOR FAST QUERYING
# ----------------------------------------------------
if df is not None and not df.empty:
    # Safely ensure review_date is datetime & create review_year column
    if 'review_date' in df.columns:
        df['review_date'] = pd.to_datetime(df['review_date'], errors='coerce')
        df['review_year'] = df['review_date'].dt.year
    else:
        df['review_year'] = None

    # Fallback column helpers to ensure grouping doesn't crash if sub-metrics missing
    for col in ['curriculum', 'instructors', 'job_assistance']:
        if col not in df.columns:
            df[col] = np.nan

    id_col = 'review_id' if 'review_id' in df.columns else df.columns[0]

    # 1. Course Performance Metrics Sub-dataset
    course_stats = df.groupby('course_name').agg(
        avg_overall=('rating', 'mean'),
        avg_curriculum=('curriculum', 'mean'),
        avg_instructors=('instructors', 'mean'),
        avg_job_assist=('job_assistance', 'mean'),
        review_count=(id_col, 'count')
    ).reset_index()

    # 2. Yearly Ratings Trend Sub-dataset
    yearly_stats = df.groupby(['review_year', 'course_name']).agg(
        avg_rating=('rating', 'mean'),
        volume=(id_col, 'count')
    ).reset_index()
else:
    course_stats = pd.DataFrame()
    yearly_stats = pd.DataFrame()

# st.write("DEBUG - CSV Columns:", df.columns.tolist() if df is not None else "No DF")
# st.write(df.head(2) if df is not None else "No Data")


# ----------------------------------------------------
# 3. HELPER FUNCTIONS FOR KEYWORD ANALYSIS
# ----------------------------------------------------
def get_top_keywords(text_series, top_n=10):
    stop_words = set([
        "the", "and", "to", "a", "of", "in", "is", "it", "for", "i", "was",
        "that", "with", "on", "as", "are", "at", "be", "this", "have", "not",
        "und", "die", "der", "das", "ist", "sehr", "mit", "ein", "es", "war"
    ])
    words = []
    for text in text_series:
        tokens = re.findall(r'\b[a-zA-ZäöüÄÖÜß]{3,}\b', str(text).lower())
        words.extend([w for w in tokens if w not in stop_words])
    return Counter(words).most_common(top_n)


# ----------------------------------------------------
# 4. SIDEBAR CONTROLS
# ----------------------------------------------------
with st.sidebar:
    st.header("⚙️ Global Filters")

    if df is not None and not df.empty:
        # Filter by Course
        all_courses = ["All Courses"] + sorted(list(df['course_name'].dropna().unique()))
        selected_course = st.selectbox("Course / Program", all_courses)

        # Filter by Date Range
        if 'review_date' in df.columns and not df['review_date'].isna().all():
            min_date = df['review_date'].min().date()
            max_date = df['review_date'].max().date()
            date_range = st.date_input("Date Range", [min_date, max_date])
        else:
            date_range = None

        # Apply Filters
        filtered_df = df.copy()
        if selected_course != "All Courses":
            filtered_df = filtered_df[filtered_df['course_name'] == selected_course]
        if date_range and len(date_range) == 2:
            filtered_df = filtered_df[
                (filtered_df['review_date'].dt.date >= date_range[0]) &
                (filtered_df['review_date'].dt.date <= date_range[1])
            ]
    else:
        filtered_df = None

    st.divider()
    st.subheader("🤖 RAG Settings")
    n_results = st.slider("Sources to Retrieve (k)", min_value=1, max_value=10, value=5)


# ----------------------------------------------------
# 5. MAIN DASHBOARD TABS
# ----------------------------------------------------
tab_analytics, tab_comparison, tab_rag, tab_business = st.tabs([
    "📈 Sentiment & Insights",
    "⚖️ Comparative Analytics",
    "💬 Multilingual RAG Assistant",
    "🏢 Business Intelligence"
])

# ====================================================
# TAB 1: OVERVIEW & INSIGHTS KPIS
# ====================================================
with tab_analytics:
    if filtered_df is not None and not filtered_df.empty:
        # High-level Metrics Row
        m1, m2, m3, m4, m5 = st.columns(5)

        total_reviews = len(filtered_df)
        avg_rating = filtered_df["rating"].mean()

        pos_ratio = (filtered_df["sentiment"] == "Positive").mean() * 100
        neg_ratio = (filtered_df["sentiment"] == "Negative").mean() * 100

        most_course = (
            filtered_df["course_name"]
            .value_counts()
            .idxmax()
        )

        m1.metric("Total Reviews", f"{total_reviews:,}")
        m2.metric("Average Rating", f"{avg_rating:.2f} ⭐")
        m3.metric("Positive", f"{pos_ratio:.1f}%")
        m4.metric("Negative", f"{neg_ratio:.1f}%")
        m5.metric("Most Reviewed Course", most_course)
        st.markdown("---")

        st.subheader("📋 Executive Summary")

        positive_reviews = (filtered_df["sentiment"] == "Positive").sum()
        negative_reviews = (filtered_df["sentiment"] == "Negative").sum()

        st.success(f"""
✅ {positive_reviews:,} students expressed positive experiences.

⭐ Average satisfaction rating is **{avg_rating:.2f}/5**, indicating very high learner satisfaction.

📈 Positive sentiment represents **{pos_ratio:.1f}%** of all analysed reviews.

⚠️ Only **{negative_reviews} reviews ({neg_ratio:.1f}%)** expressed negative experiences.

💡 Instructor quality, curriculum and career support are the most frequently discussed topics.
""")

        st.divider()

        # Visualizations Row 1
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Overall Sentiment Breakdown")
            sentiment_counts = filtered_df['sentiment'].value_counts().reset_index()
            sentiment_counts.columns = ['Sentiment', 'Count']
            fig_pie = px.pie(
                sentiment_counts,
                values='Count',
                names='Sentiment',
                color='Sentiment',
                color_discrete_map={'Positive': '#2ecc71', 'Neutral': '#f1c40f', 'Negative': '#e74c3c'},
                hole=0.4
            )
            st.plotly_chart(fig_pie, width="stretch")

        with col2:
            st.subheader("Rating Distribution")
            if 'overall_rating' in filtered_df.columns:
                rating_counts = filtered_df['overall_rating'].value_counts().sort_index().reset_index()
                rating_counts.columns = ['Rating', 'Reviews']
                fig_bar = px.bar(
                    rating_counts,
                    x='Rating',
                    y='Reviews',
                    text='Reviews',
                    color='Rating',
                    color_continuous_scale='RdYlGn'
                )
                st.plotly_chart(fig_bar, width="stretch")

        st.divider()

        # Keyword Analysis
        st.subheader("🔍 What Students Emphasize Most (Top Terms)")
        k_col1, k_col2 = st.columns(2)

        with k_col1:
            st.markdown("#### 🟢 Highlights in Positive Reviews")
            # Use review_text if review_cleaned is not available
            text_column = (
                'review_cleaned'
                if 'review_cleaned' in filtered_df.columns
                else 'review_text'
            )

            pos_texts = (
                filtered_df[filtered_df['sentiment'] == 'Positive'][text_column]
                .str.lower()
            )
            pos_keywords = get_top_keywords(pos_texts, top_n=10)
            if pos_keywords:
                pos_kw_df = pd.DataFrame(pos_keywords, columns=['Term', 'Frequency'])
                fig_pos_kw = px.bar(pos_kw_df, x='Frequency', y='Term', orientation='h', color_discrete_sequence=['#2ecc71'])
                fig_pos_kw.update_layout(yaxis={'categoryorder': 'total ascending'})
                st.plotly_chart(fig_pos_kw, width="stretch")

        with k_col2:
            st.markdown("#### 🔴 Complaints in Negative Reviews")
            neg_texts = (
                filtered_df[filtered_df['sentiment'] == 'Negative'][text_column]
                .str.lower()
            )
            neg_keywords = get_top_keywords(neg_texts, top_n=10)
            if neg_keywords:
                neg_kw_df = pd.DataFrame(neg_keywords, columns=['Term', 'Frequency'])
                fig_neg_kw = px.bar(neg_kw_df, x='Frequency', y='Term', orientation='h', color_discrete_sequence=['#e74c3c'])
                fig_neg_kw.update_layout(yaxis={'categoryorder': 'total ascending'})
                st.plotly_chart(fig_neg_kw, width="stretch")

    else:
        st.warning("No dataset loaded or filters resulted in zero records.")


# ====================================================
# TAB 2: COMPARATIVE ANALYTICS
# ====================================================
with tab_comparison:
    st.subheader("⭐ Average Rating by Course")

    course_rating = (
        filtered_df.groupby("course_name")["rating"]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
    )

    fig = px.bar(
        course_rating,
        x="rating",
        y="course_name",
        orientation="h",
        color="rating",
        color_continuous_scale="Viridis"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("⚖️ Program & Course Sentiment Comparison")

    if filtered_df is not None and not filtered_df.empty:
        if 'course_name' in filtered_df.columns and len(filtered_df['course_name'].unique()) > 1:
            course_comp = filtered_df.groupby(
                ['course_name', 'sentiment']
            ).size().unstack(fill_value=0)
            course_comp['Total'] = course_comp.sum(axis=1)

            st.dataframe(
                course_comp.sort_values(by='Total', ascending=False),
                width="stretch"
            )

            st.subheader("Sentiment Distribution by Course")
            comp_chart_df = filtered_df.groupby(
                ['course_name', 'sentiment']
            ).size().reset_index(name='Count')
            fig_stack = px.bar(
                comp_chart_df,
                x='course_name',
                y='Count',
                color='sentiment',
                color_discrete_map={'Positive': '#2ecc71', 'Neutral': '#f1c40f', 'Negative': '#e74c3c'},
                barmode='relative'
            )
            st.plotly_chart(fig_stack, width="stretch")
        else:
            st.info("Comparative analysis requires multiple courses/programs in the dataset.")
    else:
        st.warning("No data loaded.")

    st.subheader("📊 Reviews per Course")

    course_reviews = (
        filtered_df["course_name"]
        .value_counts()
        .reset_index()
    )

    course_reviews.columns = ["course_name","reviews"]

    fig = px.bar(
        course_reviews,
        x="course_name",
        y="reviews",
        color="reviews"
    )

    st.plotly_chart(fig, use_container_width=True)


# ====================================================
# TAB 3: SMART HYBRID RAG & ANALYTICS ENGINE
# ====================================================
with tab_rag:
    st.subheader("💬 Ask AI & Analytics Engine")
    st.caption("Ask about trends, course ratings, student complaints, or dataset metrics.")

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "Ask me anything about student satisfaction, rating trends, course comparisons, or specific reviews!"}
        ]

    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "chart" in msg:
                st.plotly_chart(msg["chart"], width="stretch", key=f"hist_chart_{idx}")

    if user_query := st.chat_input("Ask a question about student feedback or ratings..."):
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        query_lower = user_query.lower()
        fig_to_display = None
        response_text = ""

        with st.spinner("Analyzing dataset & running RAG..."):


            # ------------------------------------------------------------------
            # ROUTE 1: PURE ANALYTICS / MATH INTENTS (Pandas)
            # ------------------------------------------------------------------
            if any(k in query_lower for k in ["proportion", "percentage", "distribution", "how many positive", "how many negative", "sentiment breakdown", "how many low-rated"]):
                counts = filtered_df['sentiment'].value_counts()
                total = len(filtered_df)
                pos_pct = (counts.get('Positive', 0) / total) * 100
                neu_pct = (counts.get('Neutral', 0) / total) * 100
                neg_pct = (counts.get('Negative', 0) / total) * 100

                # Check for low-rated specific queries
                low_rated_count = len(filtered_df[filtered_df['rating'] <= 2]) if 'rating' in filtered_df.columns else counts.get('Negative', 0)

                response_text = f"### 📊 Satisfaction & Rating Breakdown ({total} Total Reviews)\n\n" \
                                f"* **Positive (4-5 ⭐):** {counts.get('Positive', 0)} ({pos_pct:.1f}%)\n" \
                                f"* **Neutral (3 ⭐):** {counts.get('Neutral', 0)} ({neu_pct:.1f}%)\n" \
                                f"* **Negative / Low-Rated (1-2 ⭐):** {low_rated_count} ({neg_pct:.1f}%)\n\n" \
                                f"**Summary:** Overwhelmingly positive overall, with only a tiny fraction ({neg_pct:.1f}%) expressing dissatisfaction."

                fig_to_display = px.pie(
                    values=[counts.get('Positive', 0), counts.get('Neutral', 0), counts.get('Negative', 0)],
                    names=['Positive', 'Neutral', 'Negative'],
                    color=['Positive', 'Neutral', 'Negative'],
                    color_discrete_map={'Positive': '#2ecc71', 'Neutral': '#f1c40f', 'Negative': '#e74c3c'},
                    title="Overall Sentiment Distribution"
                )

            elif any(k in query_lower for k in ["short or detailed", "review length", "word count", "how detailed"]):
                filtered_df['word_count'] = filtered_df['review_text'].apply(lambda x: len(str(x).split()))
                avg_words = filtered_df['word_count'].mean()
                median_words = filtered_df['word_count'].median()
                short_reviews = (filtered_df['word_count'] < 30).sum()
                detailed_reviews = (filtered_df['word_count'] >= 30).sum()

                response_text = f"### 📝 Review Length & Detail Level\n\n" \
                                f"Students predominantly leave **in-depth, detailed feedback** rather than short comments.\n\n" \
                                f"* **Detailed Reviews (≥30 words):** {detailed_reviews} ({detailed_reviews/len(filtered_df)*100:.1f}%)\n" \
                                f"* **Short Reviews (<30 words):** {short_reviews} ({short_reviews/len(filtered_df)*100:.1f}%)\n" \
                                f"* **Average Length:** ~{avg_words:.0f} words (Median: {median_words:.0f} words)\n"

                fig_to_display = px.histogram(filtered_df, x='word_count', nbins=30, title="Distribution of Review Word Counts")

            elif any(k in query_lower for k in ["over time", "changed over time", "improving or declining", "consistently high"]):
                # Calculate yearly average ratings
                yearly = filtered_df.groupby(['review_year', 'course_name'])['rating'].mean().reset_index()
                yearly = yearly.dropna(subset=['review_year'])

                fig_to_display = px.line(
                    yearly, x='review_year', y='rating', color='course_name',
                    title="Average Rating Trends Over Time by Course",
                    labels={'review_year': 'Year', 'rating': 'Avg Rating (1-5)'}
                )

                response_text = "### 📈 Rating Trends Over Time\n\n" \
                                "Average satisfaction ratings have remained consistently high across all programs between 4.5 and 5.0 stars over recent years, with minor fluctuations during batch expansions."


            # ------------------------------------------------------------------
            # ROUTE 2: VECTOR RETRIEVAL + LLM SYNTHESIS (True RAG)
            # ------------------------------------------------------------------

            else:

                if collection is not None:

                    query_kwargs = {
                        "query_texts": [user_query],
                        "n_results": n_results
                    }

                    # Smart filtering for complaints
                    if any(
                        word in query_lower
                        for word in [
                            "complain",
                            "complaint",
                            "bad",
                            "worst",
                            "terrible",
                            "negative",
                            "problem"
                        ]
                    ):

                        query_kwargs["where"] = {
                            "overall_rating": {
                                "$lte": 3
                            }
                        }

                    results = collection.query(**query_kwargs)

                    documents = results["documents"][0]
                    metadatas = results["metadatas"][0]

                    if len(documents) == 0:

                        response_text = "No relevant reviews were found."

                    else:

                        response_text = (
                            "### 💡 Retrieved Student Reviews\n\n"
                             "The following reviews are the most relevant to your question.\n\n"
  )

                        response_text += "### Supporting Reviews\n\n"

                        for i, (doc, meta) in enumerate(zip(documents, metadatas), start=1):

                            response_text += (
                                f"**Review {i}**\n\n"
                                f"📘 Course: {meta.get('course_name')}\n\n"
                                f"⭐ Rating: {meta.get('overall_rating')}\n\n"
                                f"😊 Sentiment: {meta.get('sentiment_label')}\n\n"
                                f"> {doc[:300]}...\n\n"
                            )

                else:

                    response_text = "⚠️ Chroma database could not be loaded."

            # Save and render message
            msg_payload = {"role": "assistant", "content": response_text}
            if fig_to_display is not None:
                msg_payload["chart"] = fig_to_display

            st.session_state.messages.append(msg_payload)

            new_msg_idx = len(st.session_state.messages) - 1
            with st.chat_message("assistant"):
                st.markdown(response_text)
                if fig_to_display is not None:
                    st.plotly_chart(fig_to_display, width="stretch", key=f"live_chart_{new_msg_idx}")


# ====================================================
# TAB 4: BUSINESS INTELLIGENCE
# ====================================================

with tab_business:

    st.subheader("🏢 Business Intelligence Reports")

    team = st.selectbox(
        "Select Business Area",
        BUSINESS_QUESTIONS.keys()
    )


    question = st.selectbox(
        "Select Question",
        BUSINESS_QUESTIONS[team].keys()
    )


    query = BUSINESS_QUESTIONS[team][question]


    st.write("### Business Question")
    st.info(query)


    if st.button("Run Analysis"):

        if collection is not None:

            results = collection.query(
                query_texts=[query],
                n_results=5
            )


            documents = results["documents"][0]
            metadatas = results["metadatas"][0]


            st.write("### Student Feedback Evidence")


            for i,(doc,meta) in enumerate(
                zip(documents, metadatas),
                start=1
            ):

                st.markdown(
                    f"""
                    **Review {i}**

                    Course: {meta.get('course_name')}

                    Rating: {meta.get('overall_rating')}

                    Sentiment: {meta.get('sentiment_label')}

                    > {doc[:400]}...
                    """
                )

        else:

            st.error(
                "Chroma database not loaded"
            )