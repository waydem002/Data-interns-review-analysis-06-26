import pandas as pd
import re
from transformers import pipeline

# Initialize Hugging Face sentiment pipeline (lightweight & modern)
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest",
    tokenizer="cardiffnlp/twitter-roberta-base-sentiment-latest",
    truncation=True,
    max_length=512
)

def compute_sentiment_scores(df: pd.DataFrame, text_col: str = 'review_text') -> pd.DataFrame:
    """Calculates sentiment labels and scores using a transformer model instead of VADER."""
    df_out = df.copy()

    labels = []
    scores = []

    for text in df_out[text_col]:
        clean_str = str(text).strip() if pd.notna(text) else ""
        if not clean_str:
            labels.append('Neutral')
            scores.append(0.5)
            continue

        try:
            # Get model prediction
            res = sentiment_pipeline(clean_str[:512])[0]
            labels.append(res['label'].capitalize()) # Positive, Neutral, Negative
            scores.append(res['score'])
        except Exception:
            labels.append('Neutral')
            scores.append(0.5)

    df_out['sentiment_label'] = labels
    df_out['sentiment_confidence'] = scores

    return df_out

def infer_course_from_text(df: pd.DataFrame) -> pd.DataFrame:
    """Fills missing course names using keyword patterns found in review text."""
    df_out = df.copy()

    keywords = {
        'Data Analytics': r'\b(data analytics|data analyst|power bi|sql|tableau|excel)\b',
        'Data Science': r'\b(data science|data scientist|machine learning|python|ai|deep learning)\b',
        'Web Development / Software Engineering': r'\b(web dev|full stack|software|javascript|react|html|css|coding)\b',
        'UX/UI Design': r'\b(ux|ui|user experience|figma|design)\b'
    }

    def find_course(row):
        if pd.notna(row['course_name']) and str(row['course_name']).strip() != '':
            return row['course_name']

        text = str(row['review_text']).lower()
        for course, pattern in keywords.items():
            if re.search(pattern, text):
                return course
        return 'General / Unspecified'

    df_out['course_name'] = df_out.apply(find_course, axis=1)
    return df_out