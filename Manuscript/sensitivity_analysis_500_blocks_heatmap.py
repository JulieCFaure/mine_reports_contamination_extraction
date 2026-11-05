"""Plot saved Pass 1 yields in six 500-chunk blocks, with mine-name joins.

Group mines by indexed corpus size (>7000 versus <=7000), independently of
selected count. Skipped mines are reported in the terminal.
Heatmaps show percent of selected chunks in each block yielding a saved record.
Saves only two PNG figures; no tables are exported.

Run in the project's GWF_NLP environment. Reads trusted local selection pickles
and FAISS indexes; no embeddings or model/API requests are made.
"""
from pathlib import Path
import argparse
import json
import pickle
import textwrap

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/EAWAG/faurejul/GWF_NLP_Code")
EXCEEDANCE = "exceedance of guideline or regulatory limit"
STARTS = range(0, 3000, 500)
BLOCKS = [f"{s}\u2013{s + 499}" for s in STARTS]


def mine_names(path):
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    names = {}
    for _, row in table.iterrows():
        mine_id = row["ID"].strip()
        name = row["JF_Name"].strip() or row.get("SP_Property_Name", "").strip()
        if mine_id and name:
            if mine_id in names and names[mine_id] != name:
                raise ValueError(f"Conflicting names for ID {mine_id}")
            names[mine_id] = name
    return names


def selection_size(folder):
    path = folder / "docs_pass1_dedup.pkl"
    if path.exists():
        with path.open("rb") as stream:
            return len(pickle.load(stream))
    path = folder / "pass1_results.pkl"
    if path.exists():
        with path.open("rb") as stream:
            saved = pickle.load(stream)
        if isinstance(saved, dict) and "docs_dedup" in saved:
            return len(saved["docs_dedup"])
    raise ValueError("Missing saved selected-chunk list; cannot infer it from positive IDs")


def corpus_size(root, mine_id):
    # Read one saved index at a time, without loading an embedding model.
    import faiss
    path = root / "faiss_indexes" / f"faiss_{mine_id}_index" / "index.faiss"
    if not path.exists():
        raise FileNotFoundError(path)
    return int(faiss.read_index(str(path)).ntotal)


def summarize(csv_path, names, root):
    folder = csv_path.parent
    mine_id = folder.parent.name
    n = selection_size(folder)
    if not 0 < n <= 3000:
        raise ValueError(f"Selected {n} chunks; only original selections of 1–3000 are included")
    df = pd.read_csv(csv_path, usecols=["chunk_id", "concern_type"])
    ids = pd.to_numeric(df["chunk_id"], errors="raise")
    if (ids.isna() | (ids < 0) | (ids >= n) | (ids % 1 != 0)).any():
        raise ValueError("CSV IDs do not match the saved selected-chunk range")
    df["chunk_id"] = ids.astype(int)
    concerns = df["concern_type"].fillna("").str.strip().str.lower()
    positive = df["chunk_id"].unique()
    exceedance = df.loc[concerns.eq(EXCEEDANCE), "chunk_id"].unique()

    errors_path = folder / "pass1_errors.json"
    errors = None
    if errors_path.exists():
        errors = {int(r["chunk_id"]) for r in json.loads(errors_path.read_text())}
        if any(i < 0 or i >= n for i in errors):
            raise ValueError("Error log IDs outside saved selection")

    try:
        total = corpus_size(root, mine_id)
        if total < n:
            raise ValueError("Index smaller than saved selection")
    except Exception as exc:
        raise ValueError(f"Cannot assign corpus-size group: {exc}") from exc
    if mine_id not in names:
        print(f"WARNING {mine_id}: name missing from lookup; showing ID")
    if errors is None:
        print(f"WARNING {mine_id}: no error log; processing-error count unknown")

    row = {
        "mine_id": mine_id, "mine": names.get(mine_id, mine_id),
        "corpus_chunks": total, "selected_chunks": n,
        "cohort": "corpus_gt7000" if total > 7000 else "corpus_le7000",
        "error_log_available": errors is not None,
        "logged_error_chunks": len(errors) if errors is not None else np.nan,
        "source_csv": str(csv_path),
    }
    for start in STARTS:
        stop = min(start + 500, n)
        available = max(0, stop - start)
        row[f"selected_{start}"] = available
        row[f"any_{start}"] = int(((positive >= start) & (positive < stop)).sum()) if available else np.nan
        row[f"exceedance_{start}"] = int(((exceedance >= start) & (exceedance < stop)).sum()) if available else np.nan
        for metric in ["any", "exceedance"]:
            row[f"{metric}_pct_{start}"] = 100 * row[f"{metric}_{start}"] / available if available else np.nan
        row[f"errors_{start}"] = sum(start <= i < stop for i in errors) if errors is not None and available else np.nan
    return row


def draw(table, title, destination, vmax):
    height = max(3.6, 0.40 * len(table) + 1.6)
    fig, axes = plt.subplots(1, 2, figsize=(18, height), sharey=True)
    bottom, top = 0.85 / height, 1 - 0.45 / height
    fig.subplots_adjust(left=0.29, right=0.91, bottom=bottom, top=top, wspace=0.10)
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad("#e8e8e8")
    if table.empty:
        for ax in axes:
            ax.axis("off")
        axes[0].text(0.1, 0.5, "No eligible mines", transform=axes[0].transAxes)
    else:
        for ax, metric, heading in zip(axes, ["any", "exceedance"],
                                      ["Chunks yielding any mention (%)", "Chunks yielding an exceedance (%)"]):
            values = table[[f"{metric}_pct_{s}" for s in STARTS]].to_numpy(float)
            im = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, vmin=0, vmax=vmax,
                           aspect="auto", interpolation="nearest")
            ax.set_title(heading, fontsize=11, pad=12)
            ax.set_xticks(range(6), BLOCKS, rotation=35, ha="right", fontsize=9)
            ax.set_xlabel("Selected chunk_id (500-chunk blocks)")
            ax.set_yticks(range(len(table)))
            ax.set_xticks(np.arange(-0.5, 6, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, len(table), 1), minor=True)
            ax.grid(which="minor", color="white", linewidth=1)
            ax.tick_params(which="both", length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            for i, (_, row) in enumerate(table.iterrows()):
                for j, start in enumerate(STARTS):
                    value = values[i, j]
                    label = "—" if np.isnan(value) else f"{value:.1f}"
                    ax.text(j, i, label, ha="center", va="center", fontsize=8,
                            color="white" if value > 0.58 * vmax else "#152b36")
        labels = []
        for _, row in table.iterrows():
            total = f"{int(row['corpus_chunks']):,}" if pd.notna(row["corpus_chunks"]) else "?"
            name = textwrap.fill(row["mine"], width=40)
            labels.append(f"{name}  [corpus={total}; selected={row['selected_chunks']:,}]")
        axes[0].set_yticklabels(labels, fontsize=8)
        axes[1].tick_params(labelleft=False)
        cax = fig.add_axes([0.93, bottom, 0.013, top - bottom])
        fig.colorbar(im, cax=cax, label="Selected chunks yielding an extraction (%)")
    fig.savefig(destination, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=ROOT)
    root = parser.parse_args().project_dir.resolve()
    names = mine_names(root / "Data" / "S_and_P_data" / "S_and_P_join_reviewed.csv")
    files = sorted((root / "outputs" / "pass1_batch").glob("*/pass1_gptoss6/pass1_consolidated_results.csv"))
    if not files:
        raise SystemExit("No original Pass 1 consolidated results found")
    rows = []
    for path in files:
        try:
            rows.append(summarize(path, names, root))
        except Exception as exc:
            print(f"SKIPPED {path.parent.parent.name}: {exc}")
    if not rows:
        raise SystemExit("No mines could be summarized; check the messages above")
    table = pd.DataFrame(rows).sort_values(["corpus_chunks", "mine"], ascending=[False, True], na_position="last")
    values = table[[f"{m}_pct_{s}" for m in ["any", "exceedance"] for s in STARTS]].to_numpy(float)
    vmax = max(10, int(np.ceil(np.nanmax(values) / 10) * 10))
    figure_dir = root / "Manuscript" / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    for cohort, title in [("corpus_gt7000", "Corpus >7,000 chunks"), ("corpus_le7000", "Corpus ≤7,000 chunks")]:
        subset = table[table["cohort"] == cohort]
        png_path = figure_dir / f"pass1_block500_{cohort}.png"
        draw(subset, title, png_path, vmax)
        print(f"Saved figure ({len(subset)} mines): {png_path}")
    print(f"Included {len(rows)}/{len(files)} mines. No new model calls.")


if __name__ == "__main__":
    main()
