from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# Settings
# =========================================================

ROOT = Path("/home/EAWAG/faurejul/GWF_NLP_Code")
INPUT = ROOT / "outputs" / "compiled_pass2_outputs"
OUTPUT = ROOT / "Manuscript" / "figures" / "commodity_contaminants"

MIN_MINES = 3       # Minimum mines per commodity group
TOP_CONTAMINANTS = 12

CONCERNS = {
    "exceedance of guideline or regulatory limit",
    "elevated levels",
}


# =========================================================
# Load data
# =========================================================

mines = pd.read_csv(
    INPUT / "mine_summary_for_map.csv",
    dtype=str,
    keep_default_na=False,
)

occ = pd.read_csv(
    INPUT / "contamination_occurrences.csv",
    dtype=str,
    keep_default_na=False,
)

def clean(series):
    return (
        series.fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
    )

for df in (mines, occ):
    df["mine_id"] = df["mine_id"].str.strip()

if mines["mine_id"].duplicated().any():
    raise ValueError("Duplicate mine IDs in the mine summary.")

# Use primary commodity only, so each mine belongs to one group.
commodity_columns = [
    c for c in ("primary_commodity_clean", "sp_primary_commodity")
    if c in mines.columns
]

if not commodity_columns:
    raise ValueError(
        "No primary commodity column found. Available columns:\n"
        + ", ".join(mines.columns)
    )

invalid = {
    "", "unknown", "not applicable", "nan", "none",
    "null", "na", "n/a", "#n/a", "?", "—",
}

mines["commodity"] = ""

for column in commodity_columns:
    values = clean(mines[column])
    use = mines["commodity"].eq("") & ~values.isin(invalid)
    mines.loc[use, "commodity"] = values[use]

if "has_pass2_rag" not in mines:
    raise ValueError("Expected has_pass2_rag in mine_summary_for_map.csv.")

has_output = clean(mines["has_pass2_rag"]).isin(
    {"true", "1", "1.0"}
)

# Exclude mines without outputs or without primary commodity metadata.
# Retain mines with valid but empty output files.
eligible = mines.loc[
    has_output & mines["commodity"].ne("")
].copy()

print(f"Inventory mines: {len(mines)}")
print(f"Without post-RAG output: {(~has_output).sum()}")
print(
    "With output but missing primary commodity:",
    (has_output & mines["commodity"].eq("")).sum(),
)

group_sizes = eligible.groupby("commodity").size().sort_values(
    ascending=False
)

print("\nPrimary commodity groups:")
print(group_sizes.to_string())

groups = group_sizes[group_sizes >= MIN_MINES]

if groups.empty:
    raise ValueError("No commodity groups meet MIN_MINES.")

eligible = eligible.loc[eligible["commodity"].isin(groups.index)]

# Select concerns and normalized contaminant names.
occ["concern"] = clean(occ["concern_type_clean"])
occ["contaminant"] = clean(occ["contaminant_clean"])

selected = occ.loc[
    occ["concern"].isin(CONCERNS)
    & ~occ["contaminant"].isin(invalid),
    ["mine_id", "contaminant"],
]

selected = selected.merge(
    eligible[["mine_id", "commodity"]],
    on="mine_id",
    how="inner",
    validate="many_to_one",
)

# Count each mine only once for each contaminant.
presence = selected.drop_duplicates(["mine_id", "contaminant"])

if presence.empty:
    raise ValueError("No matching elevated/exceedance mentions.")

# Rank contaminants by number of distinct mines, not mention counts.
ranking = (
    presence.groupby("contaminant")["mine_id"]
    .nunique()
    .sort_values(ascending=False)
)

top = ranking.head(TOP_CONTAMINANTS).index

counts_all = pd.crosstab(
    presence["commodity"], presence["contaminant"]
).reindex(index=groups.index, fill_value=0)

percentages_all = counts_all.div(groups, axis=0) * 100

counts = counts_all.reindex(columns=top, fill_value=0)
percentages = percentages_all.reindex(columns=top, fill_value=0)

print("\nMost widespread contaminants in the included groups:")
print(ranking.head(TOP_CONTAMINANTS).to_string())

print("\nPercentage of mines with an elevated/exceedance mention:")
print(percentages.round(1).to_string())


# =========================================================
# Save numerical results
# =========================================================

OUTPUT.mkdir(parents=True, exist_ok=True)

rows = []
for commodity in counts_all.index:
    for contaminant in counts_all.columns:
        rows.append({
            "Primary commodity": commodity,
            "Contaminant": contaminant,
            "Mines in group": int(groups[commodity]),
            "Mines with qualifying mention": int(
                counts_all.loc[commodity, contaminant]
            ),
            "Percentage": round(
                percentages_all.loc[commodity, contaminant], 2
            ),
        })

pd.DataFrame(rows).to_csv(
    OUTPUT / "commodity_contaminant_summary.csv", index=False
)

# Save contributing mine IDs for checking interesting patterns.
presence.to_csv(
    OUTPUT / "commodity_contaminant_mine_presence.csv", index=False
)


# =========================================================
# Heatmap
# =========================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "pdf.fonttype": 42,
})

fig, ax = plt.subplots(
    figsize=(max(9, 0.85 * len(top)), max(4, 0.65 * len(groups) + 2))
)

heatmap = ax.imshow(
    percentages.to_numpy(),
    cmap="Blues",
    vmin=0,
    vmax=100,
    aspect="auto",
)

ax.set_xticks(range(len(top)))
ax.set_xticklabels(top, rotation=45, ha="right")

ax.set_yticks(range(len(groups)))
ax.set_yticklabels([
    f"{commodity.capitalize()} (n={groups[commodity]})"
    for commodity in groups.index
])

for i, commodity in enumerate(groups.index):
    for j, contaminant in enumerate(top):
        pct = percentages.loc[commodity, contaminant]
        count = counts.loc[commodity, contaminant]

        ax.text(
            j, i,
            f"{pct:.0f}%\n({count}/{groups[commodity]})",
            ha="center",
            va="center",
            fontsize=9,
            color="white" if pct >= 60 else "#222222",
        )

ax.set_title("Reported elevated levels or guideline exceedances", pad=14)
ax.set_xlabel("Contaminant")
ax.set_ylabel("Primary commodity")

fig.colorbar(
    heatmap, ax=ax, pad=0.02,
    label="Mines with at least one qualifying mention (%)",
)

fig.tight_layout()

for extension in ("png", "pdf"):
    fig.savefig(
        OUTPUT / f"commodity_contaminants.{extension}",
        dpi=300,
        bbox_inches="tight",
    )

plt.close(fig)

print(f"\nSaved figure and CSVs to:\n{OUTPUT}")
print(
    "\nInterpretation: these are reporting patterns, not contamination "
    "prevalence. Zero means no qualifying mention was extracted. "
    "Report coverage varies between mines."
)