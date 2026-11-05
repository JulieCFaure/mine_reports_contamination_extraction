#!/usr/bin/env python3
"""Make grouped Pass 2 class-level SI tables from saved aligned comparisons.

Save this script in GWF_NLP_Code/Manuscript and run it with your usual Python.
Run pass2_test_perf_grouped.py first to create the input comparison CSV.
No model calls, new task matching, or changes to gold annotations are made here.
Only Python's standard library is required.
"""

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path("/home/EAWAG/faurejul/GWF_NLP_Code")
TABLE_DIR = ROOT / "Manuscript" / "Tables"
DEFAULT_INPUT = TABLE_DIR / "pass2_test_comparison_rows_grouped.csv"

DATASETS = ("HVC", "All BC mines", "Cadia")
FIELDS = {
    "environment_or_facility_location": "Location",
    "source_context": "Source context",
}
FIELD_ALIASES = {
    "environment_or_facility_location": "environment_or_facility_location",
    "location": "environment_or_facility_location",
    "source_context": "source_context",
    "source context": "source_context",
}
GROUPED_LABEL = "unknown / not applicable"
GROUP_LABELS = {
    "unknown", "unknown / needs rag", "not applicable", GROUPED_LABEL,
}


def clean(value):
    return " ".join(str(value or "").split())


def normalize(value):
    value = clean(value).casefold()
    return GROUPED_LABEL if value in GROUP_LABELS else value


def latex(value):
    replacements = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%",
        "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
        "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in str(value))


def display_label(label):
    # Presentation only: do not combine any additional classes.
    if label == GROUPED_LABEL:
        return "Unknown or not applicable"
    return label[:1].upper() + label[1:]


def load_comparisons(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Input not found: {path}\n"
            "Run pass2_test_perf_grouped.py first, or supply --input PATH."
        )
    groups = defaultdict(list)
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        required = {"test_set", "task_id", "field"}
        if not required <= columns:
            raise ValueError(f"Missing columns: {sorted(required - columns)}")
        if {"gold_grouped", "pre_grouped", "post_grouped"} <= columns:
            label_columns = ("gold_grouped", "pre_grouped", "post_grouped")
        elif {"gold", "pre", "post"} <= columns:
            # Raw comparison exports are also accepted; grouping happens below.
            label_columns = ("gold", "pre", "post")
        else:
            raise ValueError(
                "Expected gold_grouped/pre_grouped/post_grouped columns "
                "or gold/pre/post columns. Do not use a summary metrics CSV."
            )
        for record_number, row in enumerate(reader, start=1):
            field = FIELD_ALIASES.get(clean(row["field"]).casefold())
            if field is None:
                continue  # Other fields are covered by the overall table.
            dataset = clean(row["test_set"])
            if dataset not in DATASETS:
                raise ValueError(f"Unrecognized test set: {dataset!r}")
            task = re.sub(r"\.0+$", "", clean(row["task_id"]))
            values = tuple(normalize(row[column]) for column in label_columns)
            if not task or any(not value for value in values):
                raise ValueError(
                    f"Record {record_number}: blank task ID or label. "
                    "Resolve this in the original evaluation; no rows are dropped."
                )
            key = (dataset, field, task)
            if key in seen:
                raise ValueError(f"Duplicate comparison: {key}")
            seen.add(key)
            groups[(dataset, field)].append((task, *values))

    for dataset in DATASETS:
        task_sets = []
        for field in FIELDS:
            rows = groups[(dataset, field)]
            if not rows:
                raise ValueError(f"No comparisons for {dataset}: {field}")
            task_sets.append({row[0] for row in rows})
        if any(ids != task_sets[0] for ids in task_sets[1:]):
            raise ValueError(f"Location and source-context tasks differ for {dataset}.")
        print(f"{dataset}: {len(task_sets[0])} paired test examples")
    return groups


def class_counts(gold, predictions, label):
    tp = sum(g == label and p == label for g, p in zip(gold, predictions))
    fp = sum(g != label and p == label for g, p in zip(gold, predictions))
    fn = sum(g == label and p != label for g, p in zip(gold, predictions))
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "predicted_count": tp + fp,
    }


def evaluate(groups):
    results = []
    for field in FIELDS:
        for dataset in DATASETS:
            paired = groups[(dataset, field)]
            gold = [row[1] for row in paired]
            pre = [row[2] for row in paired]
            post = [row[3] for row in paired]
            support = Counter(gold)
            classes = sorted(set(gold + pre + post), key=lambda x: (x == GROUPED_LABEL, x))
            for label in classes:
                result = {
                    "test_set": dataset, "field": field, "class": label,
                    "n": len(paired), "support": support[label],
                }
                for stage, predictions in (("pre", pre), ("post", post)):
                    result.update({
                        f"{stage}_{key}": value
                        for key, value in class_counts(gold, predictions, label).items()
                    })
                results.append(result)
    return results


def make_table(results, field):
    title = FIELDS[field]
    slug = "location" if field == "environment_or_facility_location" else "source_context"
    heading = [
        r"\toprule",
        r"& \multicolumn{3}{c}{\textbf{Pre-RAG}} & \multicolumn{3}{c}{\textbf{Post-RAG}} & \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"\textbf{Class} & \textbf{Precision} & \textbf{Recall} & \textbf{F1}",
        r"& \textbf{Precision} & \textbf{Recall} & \textbf{F1} & \textbf{Support} \\",
        r"\midrule",
    ]
    lines = [
        "% Requires \\usepackage{booktabs,longtable,array}",
        r"\begingroup", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\begin{longtable}{@{}p{0.32\textwidth}*{6}{>{\centering\arraybackslash}p{0.083\textwidth}}>{\centering\arraybackslash}p{0.06\textwidth}@{}}",
        r"\caption{Class-level " + latex(title.lower()) +
        r" performance before and after RAG refinement on the HVC, all BC mines, and Cadia test sets, using grouped unknown and not-applicable labels.}",
        r"\label{tab:pass2_" + slug + r"_classes_grouped}\\",
        *heading, r"\endfirsthead",
        r"\multicolumn{8}{l}{\textit{Table \thetable\ continued}}\\",
        *heading, r"\endhead", r"\midrule",
        r"\multicolumn{8}{r}{\textit{Continued on next page}}\\",
        r"\endfoot", r"\bottomrule", r"\endlastfoot",
    ]
    for dataset in DATASETS:
        rows = [row for row in results if row["field"] == field and row["test_set"] == dataset]
        lines.extend([
            r"\multicolumn{8}{l}{\textbf{" + latex(dataset) +
            " ($n=" + str(rows[0]["n"]) + r"$)}}\\*",
        ])
        for row in rows:
            numbers = [
                f"{row[f'{stage}_{metric}']:.3f}"
                for stage in ("pre", "post") for metric in ("precision", "recall", "f1")
            ]
            lines.append(" & ".join([
                latex(display_label(row["class"])), *numbers, str(row["support"])
            ]) + r" \\")
        lines.append(r"\addlinespace[7pt]")
    lines.extend([
        r"\end{longtable}", r"\noindent",
        r"\textit{Notes:} Unknown, unknown / needs RAG, and not applicable are merged in both gold and predicted labels. No other classes are merged. "
        r"Support is the number of gold-labelled examples in each class and is identical before and after RAG. "
        r"For each test set, all classes present in gold or either prediction stage are shown, including predicted classes with zero gold support. "
        r"Classes absent from all three are omitted. Undefined precision, recall, and F1 scores are assigned zero. "
        r"Estimates for classes with few gold examples should be interpreted cautiously.",
        r"\par\endgroup", "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--outdir", type=Path, default=TABLE_DIR)
    args = parser.parse_args()
    results = evaluate(load_comparisons(args.input))
    args.outdir.mkdir(parents=True, exist_ok=True)
    csv_path = args.outdir / "pass2_class_metrics_grouped.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved: {csv_path}")
    for field in FIELDS:
        slug = "location" if field == "environment_or_facility_location" else "source_context"
        tex_path = args.outdir / f"pass2_{slug}_classes_grouped.tex"
        tex_path.write_text(make_table(results, field), encoding="utf-8")
        print(f"Saved: {tex_path}")
    print("Done. Existing overall performance tables were not changed.")


if __name__ == "__main__":
    main()
