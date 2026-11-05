from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# This script is saved inside Manuscript.
project_dir = Path(__file__).resolve().parent.parent

input_file = (
    project_dir
    / "outputs"
    / "sensitivity_analysis_hvc"
    / "pass1_hvc_gptoss6_novita_recovered"
    / "pass1_results.csv"
) 
#for another mine:    
# "outputs/pass1_batch/5fa1e3ec4635c865df00c420/"
# "pass1_gptoss6/pass1_consolidated_results.csv"

df = pd.read_csv(input_file)
df["chunk_id"] = pd.to_numeric(df["chunk_id"], errors="raise")

# Count each chunk only once.
positive_ids = df["chunk_id"].dropna().unique()

max_cutoff = 6000
bin_size = 100
bin_starts = list(range(0, max_cutoff, bin_size))

counts = [
    ((positive_ids >= start) & (positive_ids < start + bin_size)).sum()
    for start in bin_starts
]

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(
    bin_starts,
    counts,
    width=bin_size,
    align="edge",
    color="#237A8B",
    edgecolor="white",
)

ax.set(
    xlabel="Selected chunk position (groups of 100)",
    ylabel="Chunks with at least one extracted mention",
    title="HVC — Pass 1",
    xlim=(0, max_cutoff),
    ylim=(0, 100),
)
ax.set_axisbelow(True)
ax.grid(axis="y", alpha=0.2)
fig.tight_layout()

# Save one figure.
output_dir = project_dir / "Manuscript" / "figures"
output_dir.mkdir(parents=True, exist_ok=True)
output_file = output_dir / "hvc_extracted_chunks_per_100.png"

fig.savefig(output_file, dpi=300, bbox_inches="tight")
plt.close(fig)

print("Saved:", output_file)


















# from pathlib import Path
# import pandas as pd
# import matplotlib

# matplotlib.use("Agg")
# import matplotlib.pyplot as plt

# # Project folder containing this script.
# project_dir = Path(__file__).resolve().parent.parent

# input_file = project_dir / (
#     "outputs/pass1_batch/5fa1e40f4635c865df00cd2a/"
#     "pass1_gptoss6/pass1_consolidated_results.csv"
# )

# df = pd.read_csv(input_file)
# df["chunk_id"] = pd.to_numeric(df["chunk_id"], errors="raise")

# # Each row is one mention.
# # Cutoff N includes chunk IDs 0 through N-1.
# max_cutoff = 3000
# cutoffs = range(max_cutoff + 1)

# positive_chunk_ids = df["chunk_id"].dropna().unique()
# n_positive_chunks = [
#     (positive_chunk_ids < cutoff).sum()
#     for cutoff in cutoffs
# ]

# fig, ax = plt.subplots(figsize=(7, 4.5))
# ax.plot(cutoffs, n_positive_chunks, color="#237A8B", linewidth=2)
# ax.set(
#     xlabel="Chunk cutoff (keep chunk_id < cutoff)",
#     ylabel="Number of chunks with at least one extracted mention",
#     title="HVC — Pass 1",
#     xlim=(0, max_cutoff),
# )
# ax.set_ylim(bottom=0)
# ax.grid(alpha=0.2)
# fig.tight_layout()

# # Save only one PNG figure.
# output_dir = project_dir / "Manuscript" / "figures"
# output_dir.mkdir(parents=True, exist_ok=True)
# output_file = output_dir / "hvc_mentions_vs_cutoff.png"

# fig.savefig(output_file, dpi=300, bbox_inches="tight")
# plt.close(fig)

# print("Saved:", output_file)









############# filtering for exceednaces only 
from pathlib import Path
from textwrap import fill
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

project_dir = Path(__file__).resolve().parent.parent

mine_name = "test"
mine_id = "5fa1e3f34635c865df00c519"
max_cutoff = 6000  # Use a cutoff covered by the completed run.

input_file = (
    project_dir
    / "outputs"
    / "pass1_batch"
    / mine_id
    / "pass1_gptoss6"
    / "pass1_consolidated_results.csv"
)

df = pd.read_csv(input_file, usecols=["chunk_id", "concern_type"])
df = df.dropna(subset=["chunk_id", "concern_type"])
df["chunk_id"] = pd.to_numeric(df["chunk_id"], errors="raise")

if (df["chunk_id"] < 0).any() or (df["chunk_id"] % 1 != 0).any():
    raise ValueError("Chunk IDs must be nonnegative integers.")

df["chunk_id"] = df["chunk_id"].astype(int)
df["concern_type"] = df["concern_type"].astype(str).str.strip()

df = df[
    (df["chunk_id"] < max_cutoff)
    & (df["concern_type"] != "")
]

# Count each chunk once within each concern category.
df = df.drop_duplicates(subset=["chunk_id", "concern_type"])

if df.empty:
    raise ValueError("No concern records found within the selected cutoff.")

cutoffs = range(max_cutoff + 1)
fig, ax = plt.subplots(figsize=(10, 5))

for concern_type, group in df.groupby("concern_type", sort=True):
    # One flag per selected chunk: 1 if this concern type was extracted.
    flags = pd.Series(1, index=group["chunk_id"]).reindex(
        range(max_cutoff), fill_value=0
    )
    cumulative_counts = [0] + flags.cumsum().tolist()

    ax.plot(
        cutoffs,
        cumulative_counts,
        linewidth=2,
        label=fill(concern_type, width=35),
    )

ax.set(
    xlabel="Chunk cutoff (keep chunk_id < cutoff)",
    ylabel="Cumulative number of chunks yielding each concern type",
    title=f"{mine_name} — Pass 1",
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
fig.tight_layout()

# Save only one figure; separate filename for each mine.
output_dir = project_dir / "Manuscript" / "figures"
output_dir.mkdir(parents=True, exist_ok=True)
output_file = output_dir / f"{mine_id}_concern_types_vs_cutoff.png"

fig.savefig(output_file, dpi=300, bbox_inches="tight")
plt.close(fig)

print("Saved:", output_file)