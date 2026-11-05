from pathlib import Path
import pickle
import pandas as pd

# Script is located inside Manuscript.
project_dir = Path(__file__).resolve().parent.parent
batch_dir = project_dir / "outputs" / "pass1_batch"
output_dir = project_dir / "Manuscript" / "tables"

# Add names here if desired. Otherwise, the mine ID is displayed.
mine_names = {
    "5fa1e40f4635c865df00cd2a": "HVC",
}

tail_size = 500


def get_selected_count(folder):
    """Read the actual selected count, including chunks with no mentions."""
    docs_file = folder / "docs_pass1_dedup.pkl"
    results_file = folder / "pass1_results.pkl"

    if docs_file.exists():
        with docs_file.open("rb") as f:
            return len(pickle.load(f))

    if results_file.exists():
        with results_file.open("rb") as f:
            saved = pickle.load(f)
        if isinstance(saved, dict) and "docs_dedup" in saved:
            return len(saved["docs_dedup"])

    raise ValueError("Cannot find saved selected-chunk list")


rows = []
skipped = []

files = sorted(
    batch_dir.glob(
        "*/pass1_gptoss6/pass1_consolidated_results.csv"
    )
)

for csv_file in files:
    folder = csv_file.parent
    mine_id = folder.parent.name

    try:
        n_selected = get_selected_count(folder)

        if not 0 < n_selected <= 3000:
            raise ValueError(
                f"Selected count {n_selected} is outside the two requested groups"
            )

        df = pd.read_csv(
            csv_file,
            usecols=["chunk_id", "concern_type"],
        )
        df["chunk_id"] = pd.to_numeric(
            df["chunk_id"], errors="raise"
        )

        # Check that IDs are compatible with the saved chunk list.
        invalid_ids = (
            df["chunk_id"].isna()
            | (df["chunk_id"] < 0)
            | (df["chunk_id"] >= n_selected)
            | (df["chunk_id"] % 1 != 0)
        )
        if invalid_ids.any():
            raise ValueError(
                "CSV chunk IDs do not match the saved selected range"
            )

        df["chunk_id"] = df["chunk_id"].astype(int)
        df = df.dropna(subset=["concern_type"])
        df["concern_type"] = (
            df["concern_type"].astype(str).str.strip()
        )
        df = df[df["concern_type"] != ""]

        # One observation per chunk and concern type.
        df = df.drop_duplicates(["chunk_id", "concern_type"])

        window_size = min(tail_size, n_selected)
        window_start = n_selected - window_size

        totals = df.groupby("concern_type")["chunk_id"].nunique()

        tail_counts = (
            df[df["chunk_id"] >= window_start]
            .groupby("concern_type")["chunk_id"]
            .nunique()
        )

        row = {
            "mine": mine_names.get(mine_id, mine_id),
            "mine_id": mine_id,
            "selected_chunks": n_selected,
            "tail_window_chunks": window_size,
        }

        for concern_type, total in totals.items():
            tail_count = tail_counts.get(concern_type, 0)
            row[f"{concern_type} (%)"] = (
                100 * tail_count / total
            )

        rows.append(row)

    except Exception as exc:
        skipped.append((mine_id, str(exc)))


# Report missing data rather than guessing counts from positive chunk IDs.
for mine_id, reason in skipped:
    print(f"SKIPPED {mine_id}: {reason}")

if not rows:
    raise SystemExit(
        "\nNo mines could be summarized. Check the messages above."
    )

summary = pd.DataFrame(rows)

metadata_columns = [
    "mine",
    "mine_id",
    "selected_chunks",
    "tail_window_chunks",
]
concern_columns = sorted(
    c for c in summary.columns if c not in metadata_columns
)

summary = summary[metadata_columns + concern_columns]
summary = summary.sort_values("mine")
summary[concern_columns] = summary[concern_columns].round(1)

under_3000 = summary[summary["selected_chunks"] < 3000]
at_3000 = summary[summary["selected_chunks"] == 3000]

# Save exactly two tables.
output_dir.mkdir(parents=True, exist_ok=True)

tables = [
    ("pass1_tail500_under3000.csv", under_3000),
    ("pass1_tail500_at3000.csv", at_3000),
]

for filename, table in tables:
    output_file = output_dir / filename
    table.to_csv(output_file, index=False, na_rep="NA")
    print(f"\nSaved {len(table)} mines: {output_file}")

print(f"\nSkipped mines: {len(skipped)}")