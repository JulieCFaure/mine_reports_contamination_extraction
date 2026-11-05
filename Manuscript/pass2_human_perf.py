from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# Paths
# =========================================================


FOLDER = (
    Path.home()
    / "GWF_NLP_Code"
    / "Manuscript"
    / "Tables"
    / "agreement_results"
)

BROAD_FILE = FOLDER / "agreement_table_broad.csv"

AGREEMENT_FILE = FOLDER / "agreement_table_merged.csv"
BINARY_FILE = FOLDER / "agreement_table_downstream_binary.csv"


# =========================================================
# Labels and display order
# =========================================================

CODERS = {
    "Saeed": "Researcher 1",
    "Lukas": "Researcher 2",
    "Marc": "Researcher 3",
    "LLM pre-RAG": "LLM\nPre-RAG",
    "LLM post-RAG": "LLM\nAutomatic RAG",
    "LLM human context": "LLM\nHuman-provided\ncontext",
}


FIELDS = {
    "measurement_type": "Measurement type",
    "sample_medium": "Sample medium",
    "environment_or_facility_location": "Location — detailed",
    "environment_or_facility_location_broad": "Location — broad",
    "source_context": "Source context — detailed",
    "source_context_broad": "Source context — broad",
    "source_context_binary": "Source context — downstream vs other",
    "seasonality": "Seasonality",
    "year_of_concern": "Year of concern",
}


# =========================================================
# Read comparisons against the reference annotator
# =========================================================

results = pd.concat(
    [
        pd.read_csv(AGREEMENT_FILE),
        pd.read_csv(BROAD_FILE),
        pd.read_csv(BINARY_FILE),
    ],
    ignore_index=True,
)

rows = []

for field, field_label in FIELDS.items():
    for coder, display_label in CODERS.items():
        selected = results.loc[
            (results["Field"] == field)
            & (results["Comparison"] == f"Julie vs {coder}")
        ]

        if len(selected) != 1:
            raise ValueError(
                f"Expected one row for {field}, Julie vs {coder}; "
                f"found {len(selected)}."
            )

        row = selected.iloc[0]

        rows.append({
            "Field": field_label,
            "Coder": display_label.replace("\n", " "),
            "N": int(row["N"]),
            "Matches": int(row["Matches"]),
            "Agreement (%)": pd.to_numeric(
                row["Agreement (%)"], errors="coerce"
            ),
            "Cohen kappa": pd.to_numeric(
                row["Cohen kappa"], errors="coerce"
            ),
        })

summary = pd.DataFrame(rows)

field_order = list(FIELDS.values())
coder_order = [
    label.replace("\n", " ")
    for label in CODERS.values()
]

agreement = (
    summary.pivot(
        index="Field",
        columns="Coder",
        values="Agreement (%)",
    )
    .reindex(index=field_order, columns=coder_order)
)

kappa = (
    summary.pivot(
        index="Field",
        columns="Coder",
        values="Cohen kappa",
    )
    .reindex(index=field_order, columns=coder_order)
)


# =========================================================
# Simple heatmap
# =========================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, ax = plt.subplots(figsize=(12, 8.5))

fig.subplots_adjust(
    left=0.32,
    right=0.87,
    top=0.80,
    bottom=0.22,
)

cmap = plt.get_cmap("Blues").copy()
cmap.set_bad("#eeeeee")

values = agreement.to_numpy(dtype=float)

image = ax.imshow(
    np.ma.masked_invalid(values),
    cmap=cmap,
    vmin=0,
    vmax=100,
    aspect="auto",
)

ax.set_xticks(range(len(CODERS)))
ax.set_xticklabels(list(CODERS.values()))
ax.xaxis.tick_top()

ax.set_yticks(range(len(FIELDS)))
ax.set_yticklabels(field_order)

ax.tick_params(
    axis="both",
    which="both",
    length=0,
    pad=9,
)

# White cell borders.
ax.set_xticks(
    np.arange(-0.5, len(CODERS), 1),
    minor=True,
)
ax.set_yticks(
    np.arange(-0.5, len(FIELDS), 1),
    minor=True,
)
ax.grid(which="minor", color="white", linewidth=2)

# Separate researchers from models and the binary diagnostic.
# Separate researchers from LLM configurations.
ax.axvline(2.5, color="#777777", linewidth=1)

# Separate location, source context, and the remaining fields.
for boundary in [1.5, 3.5, 6.5]:
    ax.axhline(boundary, color="#777777", linewidth=1)

for i in range(len(FIELDS)):
    for j in range(len(CODERS)):
        pct = values[i, j]
        kap = kappa.iloc[i, j]

        pct_text = f"{pct:g}%" if pd.notna(pct) else "NA"
        kap_text = f"{kap:.2f}" if pd.notna(kap) else "NA"

        # Choose readable text based on the cell background.
        if pd.notna(pct):
            red, green, blue, _ = cmap(pct / 100)
            brightness = (
                0.299 * red + 0.587 * green + 0.114 * blue
            )
            text_color = "white" if brightness < 0.5 else "#222222"
        else:
            text_color = "#222222"

        ax.text(
            j,
            i,
            f"{pct_text}\nκ = {kap_text}",
            ha="center",
            va="center",
            fontsize=10,
            color=text_color,
            linespacing=1.5,
        )

for spine in ax.spines.values():
    spine.set_visible(False)


colorbar_ax = fig.add_axes([0.90, 0.25, 0.02, 0.45])
colorbar = fig.colorbar(image, cax=colorbar_ax)
colorbar.set_label("Agreement (%)")
colorbar.set_ticks([0, 25, 50, 75, 100])
colorbar.outline.set_visible(False)

sample_sizes = sorted(summary["N"].unique())

if len(sample_sizes) == 1:
    sample_note = f"n = {sample_sizes[0]} items per comparison."
else:
    sample_note = (
        f"n = {min(sample_sizes)}–{max(sample_sizes)} items; "
        "see summary CSV for individual sample sizes."
    )



# =========================================================
# Save
# =========================================================

FOLDER.mkdir(parents=True, exist_ok=True)

for extension in ("png", "pdf"):
    path = FOLDER / f"agreement_heatmap.{extension}"
    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    print("Saved:", path)

summary.to_csv(
    FOLDER / "agreement_heatmap_summary.csv",
    index=False,
    encoding="utf-8-sig",
)

plt.close(fig)

print("Saved:", FOLDER / "agreement_heatmap_summary.csv")