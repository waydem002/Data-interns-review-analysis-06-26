# WBS Student Review Analytics

This project analyzes online reviews of WBS Coding School to understand student satisfaction, course feedback, sentiment, and recommendation signals. It combines data cleaning, exploratory and statistical analysis, natural-language processing, review search, dashboard data engineering, and an interactive Streamlit dashboard.

The analysis currently covers **777 reviews** collected from Google Reviews, Course Report, and SwitchUp. The findings below describe those collected reviews only; they are not a representative survey of all WBS students.

## What has been done

- **Collected and prepared review data:** Excel and JSON inputs are standardized into a common schema, dates and ratings are normalized, review IDs are generated, and duplicate records are removed.
- **Explored ratings and course feedback:** The analysis examines ratings by source and course, missing data, review volume and trends, sub-metric relationships, and statistical differences between groups.
- **Analyzed review text:** A CardiffNLP RoBERTa model assigns positive, neutral, or negative sentiment labels and confidence scores. The notebooks also examine review length, language, keywords, recurring themes, and testimonial candidates.
- **Built review search and business insights:** Review documents are prepared for multilingual vector search with ChromaDB. Product, marketing, career services, and course-focused queries retrieve relevant review passages.
- **Prepared dashboard datasets:** Aggregate CSVs are generated for KPIs, ratings, yearly and source trends, sentiment, courses, product metrics, recommendations, and marketing quotes.
- **Built an interactive dashboard:** The Streamlit app includes sentiment and insight summaries, course comparisons, filters, a review retrieval interface, and business intelligence queries.

The retrieval interface returns relevant review excerpts and metadata. It does **not** use a generative language model to synthesize answers.

## Current findings

Based on the latest analysis summarized in [`report.md`](./report.md):

- The average overall rating is **4.84 out of 5**; **635 reviews (81.7%)** have a five-star rating.
- Sentiment classification labels **686 reviews (88.3%)** positive, **78 (10.0%)** neutral, and **13 (1.7%)** negative.
- The review set contains **265 Course Report**, **252 Google Reviews**, and **260 SwitchUp** records.
- Full-Stack Web & App has the largest course group (**301 reviews**, average rating **4.79**); Data Science has **224 reviews**, averaging **4.90**.
- **465 records** have a recommendation flag. A missing or false flag should not be read as an explicit negative recommendation.

These are descriptive results for the collected data, not proof of outcomes for the student population. Sentiment labels are model predictions and have not been validated against a manually labeled sample.

## Repository contents

```text
.
├── dashboards/
│   └── app.py                         # Streamlit dashboard
├── notebooks/
│   ├── 01_data_cleaning_pipeline.ipynb
│   ├── 02_eda_and_statistical_analysis.ipynb
│   ├── 03_nlp_sentiment_quote_mining.ipynb
│   ├── 04_rag_indexing_and_query.ipynb
│   └── 05_dashboard_data_engineering.ipynb
├── src/
│   ├── business_queries.py             # Curated business questions
│   ├── data_cleaning.py                 # Review normalization and deduplication
│   ├── nlp_utils.py                     # Sentiment and course inference helpers
│   └── rag_utils.py                     # Review document preparation
├── report.md                            # Findings, limitations, and privacy notes
├── requirements.txt
└── .gitignore
```

## Reproduce the workflow

Use a Python version compatible with the packages in `requirements.txt` and create a virtual environment from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.

The notebooks expect the source files at:

- `data/raw/extracted_students_reviews_old.xlsx`
- `data/raw/reviews.json`

Run the notebooks in numerical order from the repository's `notebooks/` directory:

1. `01_data_cleaning_pipeline.ipynb` combines, cleans, and deduplicates the source reviews, exporting `data/processed/combined_reviews_clean.csv`.
2. `02_eda_and_statistical_analysis.ipynb` explores ratings, courses, sources, trends, and statistical comparisons.
3. `03_nlp_sentiment_quote_mining.ipynb` adds sentiment and text analysis, exporting `data/processed/combined_reviews_with_sentiment.csv`.
4. `04_rag_indexing_and_query.ipynb` builds review retrieval assets and business-oriented insights.
5. `05_dashboard_data_engineering.ipynb` exports the dashboard summary datasets under `data/dashboard/`.

Start JupyterLab with:

```bash
jupyter lab
```

After generating the processed review CSV and ChromaDB index, launch the dashboard from the repository root:

```bash
streamlit run dashboards/app.py
```

The dashboard loads `data/processed/combined_reviews_with_sentiment.csv` and the `data/processed/chroma_db/` index. If either is missing, generate it using the notebooks first.

## Data, privacy, and limitations

The `data/` directory and `Internship_Report_WBS_Analytics.pdf` are excluded from Git. The local workspace may contain raw reviews, review-level processed files, dashboard exports, and a vector index, but these artifacts are not included in the repository. Obtain the source data separately and keep review text and derived records local unless they have been reviewed, appropriately sanitized, and approved for sharing.

Other considerations:

- Reviews are voluntarily posted on third-party platforms and may not represent the broader student population.
- The sentiment model has not been validated for this dataset; sarcasm, mixed feedback, domain-specific language, and language detection or translation errors may affect results.
- Relative review dates are interpreted using the date the cleaning pipeline runs, so rerunning it can shift those dates.
- Course groups differ in size, making averages for small groups especially sensitive to individual reviews.
- ChromaDB search retrieves matching passages; results depend on the locally generated index and may expose original review text to dashboard users.

See [`report.md`](./report.md) for the fuller summary of findings and methodological caveats.
