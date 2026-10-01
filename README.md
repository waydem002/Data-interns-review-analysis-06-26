# WBS Review Analytics

This project analyzes student reviews with a sequence of Jupyter notebooks covering data cleaning, exploratory analysis, sentiment analysis, retrieval, and dashboard data preparation. A Streamlit dashboard is provided in `dashboards/`.

## Data handling

Review source files, processed datasets, dashboard exports, and the Chroma vector index are intentionally excluded from Git because they may contain reviewer-identifiable information or quoted review text. The internship report PDF is also excluded until it has been reviewed. These files remain local; do not add them to the repository unless you have permission to share them and have checked that they are appropriately sanitized.

The dashboard expects locally generated files under `data/processed/`. To run it, first prepare the data with the notebooks, then launch it with `streamlit run dashboards/app.py` after installing the project dependencies.
