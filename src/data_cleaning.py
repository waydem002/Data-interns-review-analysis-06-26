import pandas as pd
import hashlib
import json
import re

from datetime import datetime
from dateutil.relativedelta import relativedelta
from typing import Union, Any


# ==========================================================
# DATE PARSER
# ==========================================================

def parse_relative_date(date_str: Any) -> pd.Timestamp:
    """Convert relative dates (e.g. '2 months ago') into timestamps."""

    if pd.isna(date_str) or str(date_str).strip() == "":
        return pd.NaT

    date_str = str(date_str).strip().lower()

    match = re.search(
        r"(\d+)\s+(day|week|month|year)s?\s+ago",
        date_str
    )

    if match:

        amount = int(match.group(1))
        unit = match.group(2)

        today = datetime.now()

        if unit == "day":
            return pd.Timestamp(today - relativedelta(days=amount))

        if unit == "week":
            return pd.Timestamp(today - relativedelta(weeks=amount))

        if unit == "month":
            return pd.Timestamp(today - relativedelta(months=amount))

        if unit == "year":
            return pd.Timestamp(today - relativedelta(years=amount))

    return pd.to_datetime(
        date_str,
        errors="coerce",
        format="mixed"
    )


# ==========================================================
# REVIEW ID
# ==========================================================

def generate_review_id(author, text, date):

    raw = f"{author}_{text}_{date}"

    return hashlib.md5(
        raw.encode("utf-8")
    ).hexdigest()


# ==========================================================
# CLEAN EXCEL DATA
# ==========================================================

def clean_excel_data(df: pd.DataFrame):

    clean_df = df.copy()

    rename_dict = {

        "overall_experience": "overall_rating",
        "review": "review_text",
        "date": "review_date",
        "course": "course_name",
        "format": "course_format",
        "title": "review_title",
        "verified": "verified_status"

    }

    clean_df.rename(
        columns=rename_dict,
        inplace=True
    )

    # ------------------------------------------------------
    # Standardize Source
    # ------------------------------------------------------

    clean_df["data_source"] = clean_df["source"]

    clean_df["source"] = (
        clean_df["source"]
        .replace({

            "course_report": "Course Report",

            "switchup": "SwitchUp"

        })
    )

    # ------------------------------------------------------

    clean_df["review_date"] = clean_df["review_date"].apply(parse_relative_date)

    clean_df["overall_rating"] = pd.to_numeric(
        clean_df["overall_rating"],
        errors="coerce"
    )

    clean_df["review_text"] = (
        clean_df["review_text"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    clean_df["author"] = (
        clean_df["author"]
        .fillna("Anonymous")
        .astype(str)
        .str.strip()
    )

    clean_df["review_id"] = clean_df.apply(

        lambda row:

        generate_review_id(

            row["author"],

            row["review_text"],

            row["review_date"]

        ),

        axis=1

    )

    return clean_df


# ==========================================================
# CLEAN GOOGLE JSON
# ==========================================================

def clean_json_data(json_input):

    if isinstance(json_input, str):

        with open(json_input, "r", encoding="utf-8") as f:

            raw = json.load(f)

        df = pd.json_normalize(raw)

    elif isinstance(json_input, list):

        df = pd.json_normalize(json_input)

    elif isinstance(json_input, pd.DataFrame):

        df = json_input.copy()

    else:

        raise ValueError("Unsupported input")

    rename_dict = {

        "reviewer_name": "author",

        "rating": "overall_rating",

        "review_count": "reviewer_review_count"

    }

    df.rename(
        columns=rename_dict,
        inplace=True
    )

    # ------------------------------------------------------
    # IMPORTANT FIX
    # ------------------------------------------------------

    df["data_source"] = "google_maps"

    df["source"] = "Google Reviews"

    # ------------------------------------------------------

    df["review_date"] = df["review_date"].apply(parse_relative_date)

    df["overall_rating"] = pd.to_numeric(
        df["overall_rating"],
        errors="coerce"
    )

    df["review_text"] = (
        df["review_text"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    df["author"] = (
        df["author"]
        .fillna("Anonymous")
        .astype(str)
        .str.strip()
    )

    df["review_id"] = df.apply(

        lambda row:

        generate_review_id(

            row["author"],

            row["review_text"],

            row["review_date"]

        ),

        axis=1

    )

    return df


# ==========================================================
# MERGE + DEDUPLICATION
# ==========================================================

def combine_and_deduplicate(

    df_excel,

    df_json

):

    combined = pd.concat(

        [

            df_excel,

            df_json

        ],

        ignore_index=True

    )

    before = len(combined)

    combined.drop_duplicates(

        subset=["review_id"],

        keep="first",

        inplace=True

    )

    combined.drop_duplicates(

        subset=["author", "review_text"],

        keep="first",

        inplace=True

    )

    after = len(combined)

    print(

        f"Pipeline Deduplication: Removed {before-after} duplicate reviews."

    )

    combined.sort_values(

        "review_date",

        ascending=False,

        inplace=True

    )

    combined.reset_index(

        drop=True,

        inplace=True

    )

    return combined