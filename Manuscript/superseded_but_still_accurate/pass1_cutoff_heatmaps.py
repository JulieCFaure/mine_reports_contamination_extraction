"""Two-column Pass 1 heatmaps: any extracted mention and exceedance.

Save inside GWF_NLP_Code/Manuscript and run with the GWF_NLP Python.
Uses existing, trusted CSV/pickle outputs only; no LLM/API calls.
Original zero-based chunk_id values must be preserved by consolidation.
Figures show the share of positive chunks contributed by the LAST 500.
CSV tables also include first-500 shares, counts, and yield changes.
"""

from pathlib import Path
import argparse
import json
import pickle

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Add mine names here if you have them; otherwise the full folder ID is shown.
MINE_NAMES = {"5fa1e40f4635c865df00cd2a": "HVC"}
EXCEEDANCE = "exceedance of guideline or regulatory limit"
METRICS = [
    ("any_mention", "Any extracted mention"),
    ("exceedance", "Exceedance"),
]
WINDOW = 500


def selected_count(folder):
    """Use the saved selection, never the largest positive chunk_id."""
    docs_path = folder / "docs_pass1_dedup.pkl"
    if docs_path.exists():
        with docs_path.open("rb") as stream:
            return len(pickle.load(stream))
    results_path = folder / "pass1_results.pkl"
    if results_path.exists():
        with results_path.open("rb") as stream:
            saved = pickle.load(stream)
        if isinstance(saved, dict) and "docs_dedup" in saved:
            return len(saved["docs_dedup"])
    raise ValueError("Missing saved selected-chunk list; cannot determine count")


def summarize_mine(csv_path):
    folder = csv_path.parent
    mine_id = folder.parent.name
    n_selected = selected_count(folder)
    if not 0 < n_selected <= 3000:
        raise ValueError(f"Selected count {n_selected} is outside 1-3000")

    df = pd.read_csv(csv_path, usecols=["chunk_id", "concern_type"])
    ids = pd.to_numeric(df["chunk_id"], errors="raise")
    invalid = ids.isna() | (ids < 0) | (ids >= n_selected) | (ids % 1 != 0)
    if invalid.any():
        raise ValueError("CSV chunk IDs do not match the saved selected range")
    df["chunk_id"] = ids.astype(int)
    concerns = df["concern_type"].fillna("").astype(str).str.strip().str.lower()

    # Count any saved extraction once per chunk, even if it has several types.
    positive_ids = {
        "any_mention": df["chunk_id"].unique(),
        "exceedance": df.loc[concerns == EXCEEDANCE, "chunk_id"].unique(),
    }
    error_count = np.nan  # No error log is not evidence of zero errors.
    errors_path = folder / "pass1_errors.json"
    if errors_path.exists():
        errors = json.loads(errors_path.read_text(encoding="utf-8"))
        error_count = len({int(e["chunk_id"]) for e in errors})

    window = min(WINDOW, n_selected)
    tail_start = n_selected - window
    row = {
        "mine": MINE_NAMES.get(mine_id, mine_id),
        "mine_id": mine_id,
        "selected_chunks": n_selected,
        "window_chunks": window,
        "tail_start_chunk_id": tail_start,
        "first_last_windows_overlap": tail_start < window,
        "uniform_window_share_pct": 100 * window / n_selected,
        "logged_error_chunks": error_count,
    }
    for metric, _ in METRICS:
        chunk_ids = positive_ids[metric]
        total = len(chunk_ids)
        first = int(np.sum(chunk_ids < window))
        last = int(np.sum(chunk_ids >= tail_start))
        row[f"{metric}_total_chunks"] = total
        row[f"{metric}_first_window_chunks"] = first
        row[f"{metric}_last_window_chunks"] = last
        row[f"{metric}_first_window_share_pct"] = 100 * first / total if total else np.nan
        row[f"{metric}_last_window_share_pct"] = 100 * last / total if total else np.nan
        # Equal-sized first/last windows: positive means a decline in yield.
        row[f"{metric}_yield_decrease_pct"] = 100 * (first - last) / first if first else np.nan
    return row


def draw_heatmap(table, title, destination):
    if table.empty:
        fig, ax = plt.subplots(figsize=(9, 3))
        ax.axis("off")
        ax.text(0.5, 0.5, f"{title}\nNo eligible mines", ha="center", va="center")
    else:
        table = table.sort_values("any_mention_last_window_share_pct", ascending=False)
        height = max(5.5, 0.45 * len(table) + 2.6)
        fig, ax = plt.subplots(figsize=(10, height))
        bottom, top = 1.35 / height, 1 - 0.95 / height
        fig.subplots_adjust(left=0.40, right=0.85, bottom=bottom, top=top)
        fig.suptitle(f"Pass 1 — {title}\nContribution of the final 500 selected chunks",
                     fontsize=12, y=1 - 0.15 / height)

        values = table[[f"{m}_last_window_share_pct" for m, _ in METRICS]].to_numpy(float)
        cmap = plt.get_cmap("YlGnBu").copy()
        cmap.set_bad("#eeeeee")
        im = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, vmin=0, vmax=100,
                       aspect="auto", interpolation="nearest")
        ax.set_xticks([0, 1])
        ax.set_xticklabels([label for _, label in METRICS], fontsize=10)
        ax.xaxis.tick_top()
        labels = []
        for _, row in table.iterrows():
            flag = "*" if row["window_chunks"] < WINDOW else ""
            if pd.notna(row["logged_error_chunks"]) and row["logged_error_chunks"] > 0:
                flag += " !"
            labels.append(f"{row['mine']}  [n={int(row['selected_chunks'])}]{flag}")
        ax.set_yticks(np.arange(len(table)))
        ax.set_yticklabels(labels, fontsize=8)
        ax.tick_params(axis="both", length=0, pad=6)
        ax.set_xticks([-0.5, 0.5, 1.5], minor=True)
        ax.set_yticks(np.arange(-0.5, len(table), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1)
        ax.tick_params(which="minor", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)

        for i, (_, row) in enumerate(table.iterrows()):
            for j, (metric, _) in enumerate(METRICS):
                value = values[i, j]
                total = int(row[f"{metric}_total_chunks"])
                last = int(row[f"{metric}_last_window_chunks"])
                label = "NA" if np.isnan(value) else f"{value:.1f}%\n({last}/{total})"
                color = "white" if pd.notna(value) and value >= 55 else "#162333"
                ax.text(j, i, label, ha="center", va="center", fontsize=8, color=color)

        cax = fig.add_axes([0.88, bottom, 0.02, top - bottom])
        colorbar = fig.colorbar(im, cax=cax)
        colorbar.set_label("Share of positive chunks found in the final window (%)", fontsize=9)
        colorbar.ax.tick_params(labelsize=8)
        fig.text(0.05, 0.12 / height,
                 "Cells: last-window positive chunks / all positive chunks in the selection; each chunk counted once.\n"
                 "Any mention includes exceedance. NA = no positive chunks for that column. * = fewer than 500 selected.\n"
                 "! = logged processing errors; interpret with care. First-500 comparisons and counts are in the CSV.\n"
                 "Lower shares indicate less contribution near the cutoff; they do not establish completeness beyond it.",
                 fontsize=7.5, va="bottom")
    fig.savefig(destination, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path,
                        default=Path(__file__).resolve().parent.parent,
                        help="Project root; default assumes this file is inside Manuscript")
    root = parser.parse_args().project_dir.resolve()
    pattern = "*/pass1_gptoss6/pass1_consolidated_results.csv"
    files = sorted((root / "outputs" / "pass1_batch").glob(pattern))
    if not files:
        raise SystemExit(f"No matching Pass 1 results under {root / 'outputs' / 'pass1_batch'}")
    rows = []
    for path in files:
        try:
            rows.append(summarize_mine(path))
        except Exception as exc:
            print(f"SKIPPED {path.parent.parent.name}: {exc}")
    if not rows:
        raise SystemExit("No mines could be summarized; inspect the messages above.")

    table = pd.DataFrame(rows).sort_values("any_mention_last_window_share_pct", ascending=False)
    figure_dir = root / "Manuscript" / "figures"
    table_dir = root / "Manuscript" / "tables"
    figure_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    groups = [
        ("under3000", "Fewer than 3,000 selected chunks", table[table["selected_chunks"] < 3000]),
        ("at3000", "Exactly 3,000 selected chunks", table[table["selected_chunks"] == 3000]),
    ]
    for suffix, title, subset in groups:
        csv_path = table_dir / f"pass1_tail500_two_columns_{suffix}.csv"
        png_path = figure_dir / f"pass1_tail500_two_columns_{suffix}.png"
        subset.to_csv(csv_path, index=False, na_rep="NA", float_format="%.6f")
        draw_heatmap(subset, title, png_path)
        print(f"Saved {len(subset)} mines: {csv_path}")
        print(f"Saved figure: {png_path}")
    print(f"Included {len(rows)}/{len(files)} mines; skipped {len(files) - len(rows)}.")
    print("Completed using saved results only; no LLM/API calls were made.")


if __name__ == "__main__":
    main()

