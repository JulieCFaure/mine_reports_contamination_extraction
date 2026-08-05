from pathlib import Path

import pandas as pd


# Folder containing the CSVs used by app.R
ROOT = Path("/home/EAWAG/faurejul/GWF_NLP_Code")
DATA_DIR = ROOT / "outputs" / "practicum_analyses"

mines = pd.read_csv(
    DATA_DIR / "mine_summary_for_map.csv"
)

trends = pd.read_csv(
    DATA_DIR / "annual_trends_for_map.csv"
)


# Number of mines
n_mines = (
    mines["mine_id"]
    .dropna()
    .astype(str)
    .nunique()
)


# Number of source reports
n_reports = pd.to_numeric(
    mines["n_pass1_pdfs"],
    errors="coerce",
).fillna(0).sum()


# Number of indexed PDF pages
n_pages = pd.to_numeric(
    mines["n_indexed_pdf_pages"],
    errors="coerce",
).fillna(0).sum()


# Report-year range
years = pd.to_numeric(
    trends["year"],
    errors="coerce",
).dropna()

year_min = int(years.min())
year_max = int(years.max())


print("\nDataset summary")
print("----------------")
print(f"Mines included: {n_mines:,}")
print(f"Reports used: {int(n_reports):,}")
print(f"Indexed PDF pages: {int(n_pages):,}")
print(f"Report year range: {year_min}–{year_max}")