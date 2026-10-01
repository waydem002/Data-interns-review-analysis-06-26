# WBS Student Review Analysis Report

## Executive Summary

This project analyzes online student reviews to summarize satisfaction, sentiment, course feedback, and recommendation signals. The processed dataset contains 777 reviews from Google Reviews, Course Report, and SwitchUp. The average overall rating is 4.84 out of 5.

Automated sentiment classification labels 686 reviews as positive (88.3%), 78 as neutral (10.0%), and 13 as negative (1.7%). These figures describe the collected reviews, not the views of all students. Online reviews are self-selected and should not be treated as a representative survey.

## Project Workflow

1. **Data preparation:** The cleaning pipeline combines spreadsheet and JSON review sources, standardizes source and field names, parses review dates, normalizes ratings and review text, and creates review identifiers.
2. **Exploratory analysis:** The notebooks summarize ratings, review volume, sentiment, recommendation flags, course categories, sources, and review trends over time.
3. **Sentiment and text analysis:** A CardiffNLP RoBERTa sentiment model assigns positive, neutral, or negative labels and confidence scores. Keyword analysis and quote-mining steps support further inspection of recurring themes.
4. **Review retrieval:** Review records are embedded with a multilingual Sentence Transformer model and indexed in ChromaDB. The dashboard retrieves relevant review passages for user queries.
5. **Dashboard:** A Streamlit application provides course and date filters, rating and sentiment summaries, course comparisons, and a business-query interface.

The retrieval interface currently returns matching review excerpts from the vector index; it does not use a generative language model to synthesize answers.

## Key Findings

- **High observed ratings:** The mean overall rating is 4.84/5. A total of 635 reviews (81.7%) have a five-star rating.
- **Positive sentiment dominates:** 88.3% of records are classified as positive, while 1.7% are classified as negative. Sentiment labels are model predictions, not human-verified judgments.
- **Source coverage is balanced:** The dataset includes 265 Course Report reviews, 252 Google Reviews, and 260 SwitchUp reviews.
- **Largest course groups:** Full-Stack Web & App has 301 reviews with a 4.79 average rating; Data Science has 224 reviews with a 4.90 average rating. Smaller groups have less stable averages and should not be ranked without considering their sample sizes.
- **Recommendation flag:** 465 records are marked as containing a recommendation. The remaining records should not be interpreted as explicit negative recommendations.

## Limitations

- Reviews are voluntarily posted on third-party platforms, so coverage and sentiment may differ from the broader student population. Platform audiences and review collection periods may also differ.
- The sentiment model has not been validated against a manually labelled sample for this project. Sarcasm, mixed feedback, domain-specific language, and non-English reviews may reduce its accuracy.
- Relative dates are converted using the date the cleaning pipeline runs. Reprocessing can therefore shift dates that were originally recorded as relative phrases.
- Course groups vary substantially in size. Averages for small groups are especially sensitive to individual reviews.
- Recommendation figures come from a stored boolean flag; a false or absent flag does not necessarily mean the reviewer would not recommend the program.
- The retrieval interface surfaces original review passages. Its usefulness depends on the completeness and quality of the locally generated vector index.

## Privacy and Reproducibility

Raw reviews, processed review-level data, dashboard exports, the ChromaDB index, and the internship report PDF are excluded from Git because they may contain identifying information or quoted review text. Only aggregate figures are included here. Do not publish source or review-level data without confirming permission and reviewing it for identifying details.

The analysis notebooks are numbered from `01_data_cleaning_pipeline.ipynb` through `05_dashboard_data_engineering.ipynb`. The dashboard expects locally generated files under `data/processed/`, including `combined_reviews_with_sentiment.csv` and the ChromaDB index. Those files are not included in the repository, so running the dashboard requires preparing or supplying the data locally.
