import pandas as pd
from typing import List, Dict, Any

def format_review_for_embedding(row: pd.Series) -> str:
    """Formats a review record into a structured text document optimized for dense vector retrieval."""
    course = row.get('course_name', 'General / Unspecified')
    rating = row.get('overall_rating', 'N/A')
    source = row.get('data_source', 'Unknown')
    date = row.get('review_date', 'Unknown')
    sentiment = row.get('sentiment_label', 'Neutral')
    text = str(row.get('review_text', '')).strip()

    doc = (
        f"Course: {course}\n"
        f"Rating: {rating}/5 stars\n"
        f"Sentiment: {sentiment}\n"
        f"Source: {source}\n"
        f"Date: {date}\n"
        f"Review Content:\n{text}"
    )
    return doc

def prepare_rag_documents(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Converts DataFrame records into structured document objects with metadata."""
    documents = []

    for idx, row in df.iterrows():
        doc_text = format_review_for_embedding(row)
        review_id = str(row.get('review_id', f"rev_{idx}"))

        metadata = {
            "review_id": review_id,
            "author": str(row.get('author', 'Anonymous')),
            "course_name": str(row.get('course_name', 'General / Unspecified')),
            "overall_rating": float(row.get('overall_rating', 0.0)) if pd.notna(row.get('overall_rating')) else 0.0,
            "data_source": str(row.get('data_source', '')),
            "sentiment_label": str(row.get('sentiment_label', 'Neutral'))
        }

        documents.append({
            "id": review_id,
            "text": doc_text,
            "metadata": metadata
        })

    return documents