import csv
from importlib import import_module

if __package__:
    summary = import_module(".4_pass2_test_perf_summary", package=__package__)
else:
    summary = import_module("4_pass2_test_perf_summary")

FOLDER = summary.FOLDER
DATASETS = summary.DATASETS
FIELDS = summary.FIELDS
UNKNOWN = summary.UNKNOWN
load_data = summary.load_data
# =========================================================
# Settings
# =========================================================

OUTPUT_DIR = FOLDER / "pass2_class_counts"

SELECTED_FIELDS = [
    "measurement_type",
    "sample_medium",
    "seasonality",
    "year_of_concern",
]


# =========================================================
# Helpers
# =========================================================

def divide(numerator, denominator):
    return numerator / denominator if denominator else None


def display_rate(value):
    return "--" if value is None else f"{value:.3f}"


def latex_escape(value):
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "_": r"\_",
        "#": r"\#",
        "$": r"\$",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(c, c) for c in str(value))


def display_label(value):
    if value == UNKNOWN:
        return "Unknown / not applicable"
    return value[:1].upper() + value[1:]


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# =========================================================
# Check that RAG did not change these fields
# =========================================================

def check_unchanged(grouped):
    differences = []

    for dataset in DATASETS:
        for field in SELECTED_FIELDS:
            for row in grouped[(dataset, field)]:
                if row["pre"] != row["post"]:
                    differences.append(
                        f"{dataset}, {field}, task {row['task_id']}: "
                        f"{row['pre']!r} -> {row['post']!r}"
                    )

    if differences:
        raise ValueError(
            "Some labels changed between pre- and post-RAG. "
            "Do not describe their scores as unchanged:\n"
            + "\n".join(differences[:20])
        )


# =========================================================
# Class-level metrics
# =========================================================

def calculate_table(grouped, field):
    results = []

    for dataset in DATASETS:
        records = grouped[(dataset, field)]
        gold = [row["gold"] for row in records]
        predicted = [row["post"] for row in records]

        # Same observed class universe as the main evaluation:
        # pre and post are identical for these fields.
        classes = sorted(
            set(gold) | set(predicted),
            key=lambda label: (label == UNKNOWN, label),
        )

        for label in classes:
            tp = sum(
                g == label and p == label
                for g, p in zip(gold, predicted)
            )
            fp = sum(
                g != label and p == label
                for g, p in zip(gold, predicted)
            )
            fn = sum(
                g == label and p != label
                for g, p in zip(gold, predicted)
            )

            results.append({
                "Test set": dataset,
                "Field": FIELDS[field],
                "Class": label,
                "Precision": divide(tp, tp + fp),
                "Recall": divide(tp, tp + fn),
                "F1": divide(2 * tp, 2 * tp + fp + fn),
                "Gold support": tp + fn,
                # Keep counts in the CSV for reproducibility.
                "TP": tp,
                "FP": fp,
                "FN": fn,
            })

    return results


# =========================================================
# Overleaf table
# =========================================================
def make_latex(field, rows, slug):
    bs = chr(92)
    endrow = bs * 2

    caption = (
        f"Class-level {FIELDS[field].lower()} performance on the "
        "three test sets. Predictions are unchanged by RAG, "
        "so scores apply both before and after refinement."
    )

    lines = [
        bs + "begin{table}[htbp]",
        bs + "centering",
        bs + "small",
        bs + "setlength{" + bs + "tabcolsep}{4pt}",
        bs + "caption{" + latex_escape(caption) + "}",
        bs + "label{tab:si_" + slug + "}",
        bs + "begin{tabularx}{" + bs + "textwidth}{Xrrrr}",
        bs + "toprule",
        "Class & Precision & Recall & F1 & Gold support " + endrow,
        bs + "midrule",
    ]

    for index, (dataset, n) in enumerate(DATASETS.items()):
        if index:
            lines.append(bs + "midrule")

        panel = f"{chr(65 + index)}. {dataset} ({n} examples)"

        lines.append(
            bs + "multicolumn{5}{l}{"
            + bs + "textbf{" + latex_escape(panel) + "}} "
            + endrow
        )
        lines.append(bs + "addlinespace[2pt]")

        for row in rows:
            if row["Test set"] != dataset:
                continue

            cells = [
                latex_escape(display_label(row["Class"])),
                display_rate(row["Precision"]),
                display_rate(row["Recall"]),
                display_rate(row["F1"]),
                str(row["Gold support"]),
            ]
            lines.append(" & ".join(cells) + " " + endrow)

    note = (
        "Gold support is the number of reference examples in each "
        "class. Unknown and not-applicable labels are merged. "
        "Classes absent from both gold and predictions within a "
        "test set are omitted. Dashes indicate undefined rates. "
        "Undefined class F1 values are assigned zero when calculating "
        "main-table macro-F1."
    )

    if field in {"seasonality", "year_of_concern"}:
        note += (
            " Missing gold annotations for this field are treated "
            "as unknown by the upstream evaluator."
        )

    lines.extend([
        bs + "bottomrule",
        bs + "end{tabularx}",
        bs + "par" + bs + "smallskip",
        bs + "begin{minipage}{" + bs + "textwidth}",
        bs + "footnotesize",
        bs + "textit{Notes:} " + latex_escape(note),
        bs + "end{minipage}",
        bs + "end{table}",
    ])

    return "\n".join(lines) + "\n"

# =========================================================
# Run
# =========================================================

def main():
    grouped = load_data()

    # Verify before writing any outputs.
    check_unchanged(grouped)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = []
    tex_files = []

    for field in SELECTED_FIELDS:
        rows = calculate_table(grouped, field)
        all_rows.extend(rows)

        # Preserve the existing filenames and table labels.
        slug = f"pass2_post_{field}_original_counts"

        csv_path = OUTPUT_DIR / f"{slug}.csv"
        tex_path = OUTPUT_DIR / f"{slug}.tex"

        save_csv(csv_path, rows)
        tex_path.write_text(
            make_latex(field, rows, slug),
            encoding="utf-8",
        )

        tex_files.append(tex_path.name)
        print(f"Saved: {tex_path.name}")

    combined = OUTPUT_DIR / "pass2_unchanged_class_metrics.csv"
    save_csv(combined, all_rows)

    include_file = OUTPUT_DIR / "pass2_include_unchanged.tex"
    include_file.write_text(
        "\n\n".join(
            rf"\input{{pass2_class_counts/{name}}}"
            for name in tex_files
        ) + "\n",
        encoding="utf-8",
    )

    print("\nVerified: all four fields are unchanged by RAG.")
    print(f"\nOutputs saved in:\n{OUTPUT_DIR}")
    print(f"\nOverleaf include file:\n{include_file}")


if __name__ == "__main__":
    main()