from pathlib import Path
import ast
import csv
import json
import re
import sys

# =========================================================
# Paths
# =========================================================

ROOT = Path(__file__).resolve().parent.parent
PASS1 = ROOT / "Model_dev_eval" / "Pass_1"
OUTDIR = ROOT / "Manuscript" / "Tables"

FILES = {
    "HVC": (
        PASS1 / "HVC_Performance_results" / "batch_runs" / "test"
        / "gptoss120b_together_4000t__sgn_gpt_oss_6__predict_df.csv"
    ),
    "All BC mines": (
        PASS1 / "all_mines_test" / "evaluation"
        / "results_test_eval_rows.csv"
    ),
    "Cadia": (
        PASS1 / "Cadia_mine_test" / "evaluation"
        / "results_test_eval_rows.csv"
    ),
}

EXPECTED_N = {"HVC": 80, "All BC mines": 146, "Cadia": 100}

# Applies your previously agreed HVC copper gold correction
# in memory only; original files are unchanged.
APPLY_HVC_CORRECTION = True

sys.path.insert(0, str(ROOT))
from Helper_functions.consolidate_contaminants_names import clean_contaminant


# =========================================================
# Helpers
# =========================================================

def norm(value):
    return " ".join(str(value or "").split()).casefold()


def clean_name(value):
    return norm(clean_contaminant(str(value)))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_pairs(value):
    """Supports both saved HVC lists and BC/Cadia mention strings."""
    text = str(value or "").strip()
    if not text:
        return set()

    if text.startswith("["):
        try:
            mentions = json.loads(text)
        except json.JSONDecodeError:
            mentions = ast.literal_eval(text)

        pairs = []
        for mention in mentions:
            name = mention.get("contaminant", mention.get("name"))
            concern = mention.get("concern_type", mention.get("concern"))

            if name is None or concern is None:
                raise ValueError(f"Unrecognized mention: {mention}")

            pairs.append((name, concern))
    else:
        pairs = []
        for mention in re.split(r"\s*;\s*", text):
            if "|" not in mention:
                raise ValueError(f"Unrecognized mention: {mention}")
            pairs.append(mention.split("|", 1))

    result = set()
    for name, concern in pairs:
        name, concern = clean_name(name), norm(concern)
        if not name:
            raise ValueError(
                f"Empty contaminant in saved mention: {value}"
            )
        result.add((name, concern))

    return result


def counts(gold, predicted):
    return [
        len(gold & predicted),  # TP
        len(predicted - gold),  # FP
        len(gold - predicted),  # FN
    ]


def add_counts(total, new):
    for i in range(3):
        total[i] += new[i]


def metrics(count):
    tp, fp, fn = count
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    denominator = 2 * tp + fp + fn
    f1 = 2 * tp / denominator if denominator else 0.0
    return precision, recall, f1


def fmt(value):
    return "--" if value != value else f"{value:.3f}"


# =========================================================
# Calculate performance
# =========================================================

def evaluate(dataset, path):
    rows = read_csv(path)

    if len(rows) != EXPECTED_N[dataset]:
        raise ValueError(
            f"{dataset}: expected {EXPECTED_N[dataset]} chunks, "
            f"found {len(rows)}."
        )

    gold_col = "gold_labels" if dataset == "HVC" else "gold_mentions"

    for column in [gold_col, "pred_mentions"]:
        if column not in rows[0]:
            raise ValueError(f"{path}: missing column '{column}'")

    contaminant_counts = [0, 0, 0]
    concern_counts = [0, 0, 0]
    per_class = {}

    matched_n = 0
    correction_hits = 0

    for row in rows:
        gold = parse_pairs(row[gold_col])
        predicted = parse_pairs(row["pred_mentions"])

        # Reviewed gold corrections for Cadia task 2890.
        task_id = re.sub(r"\.0+$", "", str(row.get("task_id", "")).strip())

        if dataset == "Cadia" and task_id == "2890":
            gold.update({
                (clean_name("zinc"), "decreasing trend"),
                (clean_name("cobalt"), "elevated levels"),
            })

        # Previously agreed correction, identified by PDF and text.
        if dataset == "HVC" and APPLY_HVC_CORRECTION:
            pdf = norm(row.get("pdf_name"))
            text = norm(row.get("text"))

            if (
                pdf == norm(
                    "2018 Annual Reclamation Report Volume 2 "
                    "Report 2 2019 03 28.pdf"
                )
                and "figure i-22" in text
                and "above bc total copper guideline" in text
            ):
                gold.add((
                    clean_name("total copper"),
                    "exceedance of guideline or regulatory limit",
                ))
                correction_hits += 1

        gold_names = {name for name, concern in gold}
        pred_names = {name for name, concern in predicted}

        # Contaminant extraction: all sampled chunks.
        add_counts(
            contaminant_counts,
            counts(gold_names, pred_names),
        )

        # Concern classification: only shared contaminants.
        shared = gold_names & pred_names
        matched_n += len(shared)

        # Exclude concern scoring when the gold concern is missing.
        missing_gold_concern = {
            name for name, concern in gold if not concern
        }
        eligible = shared - missing_gold_concern

        gold_cond = {
            pair for pair in gold if pair[0] in eligible
        }

        # Blank model concerns are omissions, not concern categories.
        # Any corresponding gold concern therefore counts as missed.
        pred_cond = {
            pair for pair in predicted
            if pair[0] in eligible and pair[1]
        }

        add_counts(concern_counts, counts(gold_cond, pred_cond))

        categories = {
            concern for name, concern in gold_cond | pred_cond
        }

        for category in categories:
            class_gold = {
                pair for pair in gold_cond if pair[1] == category
            }
            class_pred = {
                pair for pair in pred_cond if pair[1] == category
            }

            if category not in per_class:
                per_class[category] = [0, 0, 0]

            add_counts(
                per_class[category],
                counts(class_gold, class_pred),
            )

    if (
        dataset == "HVC"
        and APPLY_HVC_CORRECTION
        and correction_hits != 1
    ):
        raise ValueError(
            "Expected one HVC copper-correction chunk; "
            f"found {correction_hits}. Check the HVC input file."
        )

    contaminant_p, contaminant_r, contaminant_f1 = metrics(
        contaminant_counts
    )

    concern_p, concern_r, concern_micro = metrics(concern_counts)

    class_rows = []
    class_f1s = []

    for category in sorted(per_class):
        count = per_class[category]
        precision, recall, f1 = metrics(count)
        tp, fp, fn = count
        class_f1s.append(f1)

        class_rows.append({
            "Test set": dataset,
            "Concern type": category,
            "Gold support": tp + fn,
            "Predicted count": tp + fp,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
        })

    concern_macro = (
        sum(class_f1s) / len(class_f1s)
        if class_f1s else float("nan")
    )

    if not per_class:
        concern_p = concern_r = concern_micro = float("nan")

    # Check that class counts reconcile with pooled counts.
    assert [
        sum(value[i] for value in per_class.values())
        for i in range(3)
    ] == concern_counts

    summary = {
        "Test set": dataset,
        "Chunks": len(rows),
        "Contaminant precision": contaminant_p,
        "Contaminant recall": contaminant_r,
        "Contaminant micro-F1": contaminant_f1,
        "Conditional concern precision": concern_p,
        "Conditional concern recall": concern_r,
        "Conditional concern micro-F1": concern_micro,
        "Conditional concern macro-F1": concern_macro,
    }

    # Extra denominators and counts for reproducibility.
    audit = {
        "Test set": dataset,
        "Input file": str(path),
        "Matched chunk-contaminant combinations": matched_n,
        "Concern categories evaluated": len(per_class),
        "Conditional concern precision": concern_p,
        "Conditional concern recall": concern_r,
        "Contaminant TP": contaminant_counts[0],
        "Contaminant FP": contaminant_counts[1],
        "Contaminant FN": contaminant_counts[2],
        "Conditional concern TP": concern_counts[0],
        "Conditional concern FP": concern_counts[1],
        "Conditional concern FN": concern_counts[2],
        "HVC correction chunk found": correction_hits,
    }

    return summary, class_rows, audit


# =========================================================
# Overleaf table
# =========================================================

def make_latex(rows):
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{Identification Pass contaminant extraction "
        r"and conditional concern-type performance.}",
        r"\label{tab:pass1_extraction_performance}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"& & \multicolumn{3}{c}{Contaminant extraction}"
        r" & \multicolumn{4}{c}{Conditional concern classification} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-9}",
        r"Test set & Chunks & Precision & Recall & Micro-F1"
        r" & Precision & Recall & Micro-F1 & Macro-F1 \\",
        r"\midrule",
    ]

    columns = [
        "Contaminant precision",
        "Contaminant recall",
        "Contaminant micro-F1",
        "Conditional concern precision",
        "Conditional concern recall",
        "Conditional concern micro-F1",
        "Conditional concern macro-F1",
    ]

    for row in rows:
        cells = [
            row["Test set"],
            str(row["Chunks"]),
            *[fmt(row[column]) for column in columns],
        ]
        lines.append(" & ".join(cells) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\par\smallskip",
        r"\begin{minipage}{0.98\linewidth}",
        r"\footnotesize",
        r"\textit{Notes:} HVC was sampled before filtering; "
        r"all-BC and Cadia chunks were sampled from Identification "
        r"Pass outputs. Recall for the latter two sets therefore "
        r"excludes concerns in discarded chunks. "
        r"Contaminant extraction uses all sampled chunks. "
        r"Concern classification is restricted to contaminants "
        r"identified in both gold and predictions within the same "
        r"chunk and with no missing gold concern labels. "
        r"Conditional scores do not penalize missed contaminants. "
        r"Precision, recall and micro-F1 pool counts across chunks. "
        r"Macro-F1 gives equal weight to concern categories observed "
        r"in either gold or predictions in the conditional subset; "
        r"categories absent from both are excluded. "
        r"Repeated identical labels within a chunk are counted once. "
        r"Undefined per-class scores are assigned zero; "
        r"an empty conditional evaluation is shown as --.",
    ])

    if APPLY_HVC_CORRECTION:
        lines.append(
            r"HVC includes the reviewed copper-exceedance "
            r"gold correction for Figure~I-22."
        )

    lines.extend([
        r"\end{minipage}",
        r"\end{table}",
    ])

    return "\n".join(lines) + "\n"
# =========================================================
# Run
# =========================================================

def main():
    summaries = []
    class_rows = []
    audits = []

    for dataset, path in FILES.items():
        print(f"\nReading {dataset}:\n{path}")

        summary, classes, audit = evaluate(dataset, path)
        summaries.append(summary)
        class_rows.extend(classes)
        audits.append(audit)

        print(
            "Contaminant micro-F1: "
            f"{fmt(summary['Contaminant micro-F1'])}"
        )
        print(
            "Conditional concern micro-F1: "
            f"{fmt(summary['Conditional concern micro-F1'])}"
        )
        print(
            "Conditional concern macro-F1: "
            f"{fmt(summary['Conditional concern macro-F1'])}"
        )

    OUTDIR.mkdir(parents=True, exist_ok=True)

    main_csv = OUTDIR / "pass1_extraction_performance.csv"
    main_tex = OUTDIR / "pass1_extraction_performance.tex"
    class_csv = OUTDIR / "pass1_conditional_concern_classes.csv"
    audit_csv = OUTDIR / "pass1_extraction_counts.csv"

    save_csv(main_csv, summaries)
    save_csv(audit_csv, audits)

    if class_rows:
        save_csv(class_csv, class_rows)

    main_tex.write_text(make_latex(summaries), encoding="utf-8")

    print("\nSaved:")
    for path in [main_csv, main_tex, audit_csv]:
        print(path)
    if class_rows:
        print(class_csv)


if __name__ == "__main__":
    main()

# =========================================================
# Heatmap of the generated table
# =========================================================

from pathlib import Path
import re

import numpy as np
import matplotlib.pyplot as plt


heatmap_folder = (
    Path.home()
    / "GWF_NLP_Code"
    / "Manuscript"
    / "Tables"
)

heatmap_input = heatmap_folder / "pass1_extraction_performance.tex"
heatmap_output = heatmap_folder / "pass1_extraction_heatmap"

table_text = heatmap_input.read_text(encoding="utf-8")

datasets = ["HVC", "All BC mines", "Cadia"]
scores = []
row_labels = []

for dataset in datasets:
    pattern = (
        rf"^\s*{re.escape(dataset)}\s*&\s*(\d+)"
        + r"\s*&\s*([0-9]+(?:\.[0-9]+)?)" * 7
        + r"\s*\\\\"
    )

    matches = list(
        re.finditer(pattern, table_text, flags=re.MULTILINE)
    )

    if len(matches) != 1:
        raise ValueError(
            f"Expected one table row for {dataset}; "
            f"found {len(matches)} in {heatmap_input}"
        )

    match = matches[0]
    n = int(match.group(1))

    scores.append([
        float(match.group(i))
        for i in range(2, 9)
    ])
    row_labels.append(f"{dataset}\n(n = {n})")

scores = np.asarray(scores)

if not np.all(
    np.isfinite(scores) & (scores >= 0) & (scores <= 1)
):
    raise ValueError("All scores must be between 0 and 1.")


# Plot settings
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, ax = plt.subplots(figsize=(11, 3.5))

fig.subplots_adjust(
    left=0.16,
    right=0.89,
    top=0.72,
    bottom=0.08,
)

cmap = plt.get_cmap("Blues")

heatmap = ax.imshow(
    scores,
    cmap=cmap,
    vmin=0,
    vmax=1,
    aspect="auto",
    interpolation="nearest",
)

ax.set_xticks(range(7))
ax.set_xticklabels([
    "Precision",
    "Recall",
    "Micro-F1",
    "Precision",
    "Recall",
    "Micro-F1",
    "Macro-F1",
])
ax.xaxis.tick_top()

ax.set_yticks(range(3))
ax.set_yticklabels(row_labels)

ax.tick_params(
    axis="both",
    which="both",
    length=0,
    pad=10,
)

# Column group headings
ax.text(
    1.5 / 7,
    1.25,
    "Contaminant extraction",
    transform=ax.transAxes,
    ha="center",
    fontweight="bold",
    fontsize=11,
)

ax.text(
    5 / 7,
    1.25,
    "Conditional concern classification",
    transform=ax.transAxes,
    ha="center",
    fontweight="bold",
    fontsize=11,
)

# Cell borders
ax.set_xticks(np.arange(-0.5, 7, 1), minor=True)
ax.set_yticks(np.arange(-0.5, 3, 1), minor=True)
ax.grid(which="minor", color="white", linewidth=2)

# Separate the two metric groups
ax.axvline(2.5, color="#555555", linewidth=1.5)

# Scores inside cells
for i in range(scores.shape[0]):
    for j in range(scores.shape[1]):
        value = scores[i, j]

        red, green, blue, _ = cmap(value)
        brightness = (
            0.299 * red
            + 0.587 * green
            + 0.114 * blue
        )

        ax.text(
            j,
            i,
            f"{value:.3f}",
            ha="center",
            va="center",
            color="white" if brightness < 0.5 else "#222222",
            fontsize=11,
        )

for spine in ax.spines.values():
    spine.set_visible(False)

# Color scale
colorbar_ax = fig.add_axes([0.92, 0.10, 0.018, 0.60])
colorbar = fig.colorbar(heatmap, cax=colorbar_ax)
colorbar.set_label("Score")
colorbar.set_ticks([0, 0.25, 0.5, 0.75, 1])
colorbar.outline.set_visible(False)

# Save PNG and vector PDF
for extension in ("png", "pdf"):
    output_path = heatmap_output.with_suffix(f".{extension}")

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    print("Saved:", output_path)

plt.close(fig)