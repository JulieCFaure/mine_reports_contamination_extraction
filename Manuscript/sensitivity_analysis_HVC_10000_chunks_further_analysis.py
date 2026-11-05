from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

project_dir = Path(__file__).resolve().parent.parent

input_dir = project_dir / (
    "outputs/sensitivity_analysis_hvc/"
    "pass1_hvc_gptoss6_novita_recovered"
)

figure_dir = project_dir / "Manuscript" / "figures"
table_dir = project_dir / "Manuscript" / "tables"
figure_dir.mkdir(parents=True, exist_ok=True)
table_dir.mkdir(parents=True, exist_ok=True)

cutoff = 3000

summary = json.loads(
    (input_dir / "recovery_summary.json").read_text()
)
max_cutoff = int(summary["selected_chunks"])

df = pd.read_csv(input_dir / "pass1_post_final_dataset_consolidation.csv")
df["chunk_id"] = pd.to_numeric(df["chunk_id"], errors="raise")

# Keep only exceedances.
df = df[
    df["concern_type"].fillna("").str.strip().str.lower()
    == "exceedance of guideline or regulatory limit"
].copy()

# Normalize spelling case and whitespace, without merging synonyms.
df["contaminant_key"] = (
    df["contaminant"]
    .fillna("")
    .astype(str)
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

# Normalize report years, including values such as 2020.0.
df["year_key"] = (
    df["year_pdf"]
    .fillna("")
    .astype(str)
    .str.strip()
    .str.lower()
    .str.replace(r"^(\d{4})\.0+$", r"\1", regex=True)
    .replace({"unknown": "", "none": "", "nan": "", "n/a": ""})
)

df = df[df["contaminant_key"] != ""].sort_values("chunk_id")

if df.empty:
    raise ValueError("No exceedance records with contaminant names found.")

# First selected chunk in which each contaminant appears.
first_contaminants = df.drop_duplicates("contaminant_key")

# First appearance of each contaminant–report-year combination.
# Missing years are excluded from this comparison.
with_year = df[df["year_key"] != ""]
first_pairs = with_year.drop_duplicates(["contaminant_key", "year_key"])

# =========================================================
# Print what was added after chunk 3000
# =========================================================

comparisons = [
    ("Contaminants", first_contaminants),
    ("Contaminant–report-year combinations", first_pairs),
]

for label, first_rows in comparisons:
    before = (first_rows["chunk_id"] < cutoff).sum()
    added = (first_rows["chunk_id"] >= cutoff).sum()

    print(f"\n{label}")
    print("Found before chunk 3000:", before)
    print("First found at or after chunk 3000:", added)
    print("Total observed:", len(first_rows))

print(
    "\nExceedance rows excluded from the year comparison:",
    (df["year_key"] == "").sum(),
)

# =========================================================
# Plot cumulative distinct information
# =========================================================

cutoffs = np.arange(max_cutoff + 1)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

for ax, (label, first_rows) in zip(axes, comparisons):
    first_ids = np.sort(first_rows["chunk_id"].to_numpy())
    cumulative = np.searchsorted(first_ids, cutoffs, side="left")

    ax.step(cutoffs, cumulative, where="post", color="#237A8B", linewidth=2)
    ax.axvline(cutoff, color="black", linestyle="--", linewidth=1)

    ax.set(
        title=label,
        xlabel="Selected chunk cutoff",
        ylabel="Cumulative distinct count",
        xlim=(0, max_cutoff),
    )
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.2)

fig.suptitle("HVC — information represented in extracted exceedances")
fig.text(
    0.02, 0.02,
    "Dashed line: 3,000 chunks. Year = report year. "
    "Unresolved chunks are excluded.",
    fontsize=8,
)
fig.tight_layout(rect=[0, 0.08, 1, 0.92])

figure_file = figure_dir / "hvc_exceedance_information_vs_cutoff.png"
fig.savefig(figure_file, dpi=300, bbox_inches="tight")
plt.close(fig)

# =========================================================
# Export later evidence for inspection
# =========================================================

early = df[df["chunk_id"] < cutoff]
late = df[df["chunk_id"] >= cutoff].copy()

early_contaminants = set(early["contaminant_key"])
early_pairs = set(
    early.loc[
        early["year_key"] != "",
        ["contaminant_key", "year_key"],
    ].itertuples(index=False, name=None)
)

late["new_contaminant_after_3000"] = (
    ~late["contaminant_key"].isin(early_contaminants)
)

late["new_contaminant_year_after_3000"] = [
    (contaminant, year) not in early_pairs if year else pd.NA
    for contaminant, year in zip(late["contaminant_key"], late["year_key"])
]

columns = [
    "chunk_id",
    "contaminant",
    "year_pdf",
    "pdf_name",
    "new_contaminant_after_3000",
    "new_contaminant_year_after_3000",
    "evidence",
    "context",
    "text",
]

table_file = table_dir / "hvc_later_exceedances_for_review.csv"
late[columns].to_csv(table_file, index=False, na_rep="NA")

print("\nSaved figure:", figure_file)
print("Saved review table:", table_file)