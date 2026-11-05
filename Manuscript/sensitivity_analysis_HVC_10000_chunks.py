from pathlib import Path
from textwrap import fill
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Script is saved inside Manuscript.
project_dir = Path(__file__).resolve().parent.parent

input_dir = project_dir / (
    "outputs/sensitivity_analysis_hvc/"
    "pass1_hvc_gptoss6_novita_recovered"
)

output_dir = project_dir / "Manuscript" / "figures"
output_dir.mkdir(parents=True, exist_ok=True)

# Read the recovered results and actual selection size.
df = pd.read_csv(input_dir / "pass1_results.csv")

summary = json.loads(
    (input_dir / "recovery_summary.json").read_text()
)
max_cutoff = int(summary["selected_chunks"])  # 9802
unresolved = int(summary["unresolved_chunks"])  # 8

df["chunk_id"] = pd.to_numeric(df["chunk_id"], errors="raise")

if (
    df["chunk_id"].isna()
    | (df["chunk_id"] < 0)
    | (df["chunk_id"] >= max_cutoff)
    | (df["chunk_id"] % 1 != 0)
).any():
    raise ValueError("Invalid chunk IDs.")

df["chunk_id"] = df["chunk_id"].astype(int)

# =========================================================
# 1. Chunks yielding mentions per 100 selected chunks
# =========================================================

positive_ids = df["chunk_id"].unique()

bin_size = 100
bin_starts = np.arange(0, max_cutoff, bin_size)
bin_widths = np.minimum(bin_size, max_cutoff - bin_starts)

counts = [
    ((positive_ids >= start) & (positive_ids < start + width)).sum()
    for start, width in zip(bin_starts, bin_widths)
]

fig, ax = plt.subplots(figsize=(10, 4.5))

ax.bar(
    bin_starts,
    counts,
    width=bin_widths,
    align="edge",
    color="#237A8B",
    edgecolor="white",
    linewidth=0.5,
)

ax.axvline(
    3000,
    color="black",
    linestyle="--",
    linewidth=1,
    label="Original 3,000-chunk cutoff",
)

ax.set(
    xlabel="Selected chunk position (groups of 100)",
    ylabel="Chunks with at least one extracted mention",
    title="HVC — Pass 1 (Novita)",
    xlim=(0, max_cutoff),
    ylim=(0, 100),
)

ax.legend(frameon=False)
ax.set_axisbelow(True)
ax.grid(axis="y", alpha=0.2)

fig.text(
    0.02, 0.02,
    f"{unresolved} unresolved chunks excluded from positive counts. "
    f"Final bar contains {int(bin_widths[-1])} selected chunks.",
    fontsize=8,
)

fig.tight_layout(rect=[0, 0.07, 1, 1])

output_file = output_dir / "hvc_novita_extracted_chunks_per_100.png"
fig.savefig(output_file, dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved:", output_file)

# =========================================================
# 2. Cumulative positive chunks by concern type
# =========================================================

concern_df = df.dropna(subset=["concern_type"]).copy()
concern_df["concern_type"] = (
    concern_df["concern_type"].astype(str).str.strip().str.lower()
)
concern_df = concern_df[concern_df["concern_type"] != ""]

# Count each chunk once within each concern type.
concern_df = concern_df.drop_duplicates(["chunk_id", "concern_type"])

# Uncomment these lines to show ONLY exceedances:
# concern_df = concern_df[
#     concern_df["concern_type"]
#     == "exceedance of guideline or regulatory limit"
# ]

cutoffs = np.arange(max_cutoff + 1)

fig, ax = plt.subplots(figsize=(10, 5))

for concern_type, group in concern_df.groupby("concern_type", sort=True):
    chunk_ids = np.sort(group["chunk_id"].unique())

    # Cutoff N includes chunk IDs strictly below N.
    cumulative_counts = np.searchsorted(chunk_ids, cutoffs, side="left")

    ax.plot(
        cutoffs,
        cumulative_counts,
        linewidth=2,
        label=fill(concern_type, width=35),
    )

ax.axvline(3000, color="black", linestyle="--", linewidth=1)

ax.set(
    xlabel="Chunk cutoff (keep chunk_id < cutoff)",
    ylabel="Cumulative chunks yielding each concern type",
    title="HVC — Pass 1 (Novita)",
    xlim=(0, max_cutoff),
)

ax.set_ylim(bottom=0)
ax.grid(alpha=0.2)

ax.legend(
    title="Concern type",
    loc="upper left",
    bbox_to_anchor=(1.02, 1),
    frameon=False,
    fontsize=9,
)

fig.text(
    0.02, 0.02,
    f"{unresolved} unresolved chunks excluded. "
    "Dashed line: original 3,000-chunk cutoff.",
    fontsize=8,
)

fig.tight_layout(rect=[0, 0.07, 1, 1])

output_file = output_dir / "hvc_novita_concern_types_vs_cutoff.png"
fig.savefig(output_file, dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved:", output_file)