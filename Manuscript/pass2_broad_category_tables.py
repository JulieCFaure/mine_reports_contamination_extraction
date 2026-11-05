from pathlib import Path
from collections import defaultdict
import csv


# ============================================================
# Paths
# ============================================================

ROOT = Path("/home/EAWAG/faurejul/GWF_NLP_Code")
FOLDER = ROOT / "Manuscript" / "Tables"

INPUT_FILE = FOLDER / "pass2_test_comparison_rows_grouped.csv"

DATASETS = ("HVC", "All BC mines", "Cadia")
STAGES = ("pre", "post")

LOCATION_FIELD = "environment_or_facility_location"
SOURCE_FIELD = "source_context"

UNKNOWN = "Unknown / not applicable"
INVALID = "Unmapped prediction"


# ============================================================
# Groupings
# ============================================================

def clean(value):
    return " ".join(str(value or "").split())


def normalize(value):
    return clean(value).casefold()


UNKNOWN_LABELS = {
    "unknown",
    "unknown / needs rag",
    "not applicable",
    "unknown / not applicable",
    "unknown_or_not_applicable",
}

DOWNSTREAM_LABELS = {
    "downstream of tailings",
    "downstream of waste rock",
    "downstream of both tailings and waste rock",
    "downstream of unspecified mine influence",
}

LOCATION_GROUPS = {
    "Surface-water bodies / seepage": {
        "creek or river or lake",
        "seepage",
    },
    "Groundwater": {
        "groundwater / monitoring well",
    },
    "Mine facilities / site locations": {
        "broad mine site / plant site",
        "pit",
        "tailings facility",
        "waste rock / waste dumps",
        "permitted discharge site",
    },
    UNKNOWN: UNKNOWN_LABELS,
}

LOCATION_LOOKUP = {
    label: group
    for group, labels in LOCATION_GROUPS.items()
    for label in labels
}

LOCATION_ORDER = list(LOCATION_GROUPS)


def group_source(label):
    if normalize(label) in DOWNSTREAM_LABELS:
        return "Downstream of mine influence"
    return "All other labels"


def group_location(label, is_gold=False):
    normalized = normalize(label)

    if normalized in LOCATION_LOOKUP:
        return LOCATION_LOOKUP[normalized]

    if is_gold:
        raise ValueError(
            f"Unrecognized GOLD location: {label!r}. "
            "Add its intended mapping to LOCATION_GROUPS."
        )

    # Keep invalid predictions separate so they remain errors.
    return UNKNOWN


# ============================================================
# Metrics
# ============================================================

def divide(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def class_metrics(gold, predicted, label):
    tp = sum(g == label and p == label for g, p in zip(gold, predicted))
    fp = sum(g != label and p == label for g, p in zip(gold, predicted))
    fn = sum(g == label and p != label for g, p in zip(gold, predicted))
    tn = len(gold) - tp - fp - fn

    return {
        "precision": divide(tp, tp + fp),
        "recall": divide(tp, tp + fn),
        "f1": divide(2 * tp, 2 * tp + fp + fn),
        "support": sum(g == label for g in gold),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def accuracy(gold, predicted):
    return divide(
        sum(g == p for g, p in zip(gold, predicted)),
        len(gold),
    )


# ============================================================
# File helpers
# ============================================================

def save_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to save: {path}")

    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tex_escape(value):
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(c, c) for c in str(value))


def tex_row(values):
    return " & ".join(str(value) for value in values) + r" \\"


def save_table(path, caption, label, headers, rows, note):
    columns = "l" + "r" * (len(headers) - 1)

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{" + tex_escape(caption) + "}",
        r"\label{" + label + "}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{" + columns + "}",
        r"\toprule",
        tex_row([tex_escape(h) for h in headers]),
        r"\midrule",
    ]

    lines.extend(
        tex_row([tex_escape(value) for value in row])
        for row in rows
    )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        "}",
        r"\par\medskip",
        r"\begin{minipage}{\textwidth}",
        r"\footnotesize",
        tex_escape(note),
        r"\end{minipage}",
        r"\end{table}",
    ])

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ============================================================
# Load and regroup saved comparisons
# ============================================================

def load_data():
    grouped = defaultdict(list)
    audit = []
    unexpected = []
    seen = set()

    with INPUT_FILE.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)

        required = {
            "test_set",
            "task_id",
            "field",
            "gold_grouped",
            "pre_grouped",
            "post_grouped",
        }

        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing input columns: {sorted(missing)}")

        for row in reader:
            field = clean(row["field"])
            if field not in {LOCATION_FIELD, SOURCE_FIELD}:
                continue

            dataset = clean(row["test_set"])
            task = clean(row["task_id"])

            if dataset not in DATASETS:
                raise ValueError(f"Unexpected dataset: {dataset!r}")
            if not task:
                raise ValueError("An input row has no task_id.")

            key = (dataset, field, task)
            if key in seen:
                raise ValueError(f"Duplicate comparison: {key}")
            seen.add(key)

            original = {
                stage: clean(row[f"{stage}_grouped"])
                for stage in ("gold", "pre", "post")
            }

            if any(not value for value in original.values()):
                raise ValueError(
                    f"Blank label in {key}. Resolve it in the original "
                    "evaluation rather than silently assigning a category."
                )

            if field == SOURCE_FIELD:
                mapped = {
                    stage: group_source(value)
                    for stage, value in original.items()
                }
            else:
                mapped = {
                    stage: group_location(value, is_gold=(stage == "gold"))
                    for stage, value in original.items()
                }

                for stage in STAGES:
                    if normalize(original[stage]) not in LOCATION_LOOKUP:
                        unexpected.append(
                            (dataset, task, stage, original[stage])
                        )

            grouped[(dataset, field)].append(mapped)

            audit.append({
                "test_set": dataset,
                "task_id": task,
                "field": field,
                "gold_original": original["gold"],
                "pre_original": original["pre"],
                "post_original": original["post"],
                "gold_broad": mapped["gold"],
                "pre_broad": mapped["pre"],
                "post_broad": mapped["post"],
            })

    for dataset in DATASETS:
        for field in (LOCATION_FIELD, SOURCE_FIELD):
            if not grouped[(dataset, field)]:
                raise ValueError(f"No comparisons for {dataset}: {field}")

    return grouped, audit, unexpected


# ============================================================
# Main
# ============================================================

def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    grouped, audit, unexpected = load_data()

    binary_rows = []
    location_rows = []
    location_summary = []

    for dataset in DATASETS:

        # ----------------------------------------------------
        # Binary source context
        # ----------------------------------------------------

        records = grouped[(dataset, SOURCE_FIELD)]
        gold = [row["gold"] for row in records]

        binary = {
            "test_set": dataset,
            "n": len(gold),
            "downstream_support": gold.count(
                "Downstream of mine influence"
            ),
        }

        for stage in STAGES:
            predicted = [row[stage] for row in records]
            metrics = class_metrics(
                gold,
                predicted,
                "Downstream of mine influence",
            )

            binary[f"{stage}_accuracy"] = accuracy(gold, predicted)

            for metric in ("precision", "recall", "f1", "tp", "tn", "fp", "fn"):
                binary[f"{stage}_{metric}"] = metrics[metric]

        binary_rows.append(binary)

        # ----------------------------------------------------
        # Broad location categories
        # ----------------------------------------------------

        records = grouped[(dataset, LOCATION_FIELD)]
        gold = [row["gold"] for row in records]
        predictions = {
            stage: [row[stage] for row in records]
            for stage in STAGES
        }

        # Use the same observed class set for pre and post.
        observed = set(gold) | set(predictions["pre"]) | set(predictions["post"])
        classes = [
            label
            for label in LOCATION_ORDER + [INVALID]
            if label in observed
        ]

        stage_metrics = {
            stage: {
                label: class_metrics(gold, predictions[stage], label)
                for label in classes
            }
            for stage in STAGES
        }

        for label in classes:
            result = {
                "test_set": dataset,
                "category": label,
                "n": len(gold),
                "support": gold.count(label),
            }

            for stage in STAGES:
                for metric in ("precision", "recall", "f1"):
                    result[f"{stage}_{metric}"] = (
                        stage_metrics[stage][label][metric]
                    )

            location_rows.append(result)

        result = {
            "test_set": dataset,
            "n": len(gold),
            "n_scored_classes": len(classes),
        }

        for stage in STAGES:
            result[f"{stage}_accuracy"] = accuracy(
                gold, predictions[stage]
            )
            result[f"{stage}_macro_f1"] = (
                sum(stage_metrics[stage][label]["f1"] for label in classes)
                / len(classes)
            )

        location_summary.append(result)

    # --------------------------------------------------------
    # CSV outputs
    # --------------------------------------------------------

    save_csv(FOLDER / "pass2_source_binary.csv", binary_rows)
    save_csv(FOLDER / "pass2_location_broad_classes.csv", location_rows)
    save_csv(FOLDER / "pass2_location_broad_summary.csv", location_summary)
    save_csv(FOLDER / "pass2_broad_category_comparisons.csv", audit)

    # --------------------------------------------------------
    # Overleaf: binary source table
    # --------------------------------------------------------

    save_table(
        FOLDER / "pass2_source_binary.tex",
        caption=(
            "Binary source-context performance before and after RAG. "
            "Precision, recall and F1 refer to downstream of mine influence."
        ),
        label="tab:pass2_source_binary",
        headers=[
            "Dataset", "N",
            "Pre accuracy", "Pre precision", "Pre recall", "Pre F1",
            "Post accuracy", "Post precision", "Post recall", "Post F1",
        ],
        rows=[
            [
                row["test_set"],
                row["n"],
                *[
                    f"{row[f'{stage}_{metric}']:.3f}"
                    for stage in STAGES
                    for metric in ("accuracy", "precision", "recall", "f1")
                ],
            ]
            for row in binary_rows
        ],
        note=(
            "Downstream combines tailings, waste rock, both tailings and "
            "waste rock, and unspecified mine influence. All other labels "
            "include unknown and not applicable; this category does not "
            "establish absence of downstream influence."
        ),
    )

    # --------------------------------------------------------
    # Overleaf: location class table
    # --------------------------------------------------------

    save_table(
        FOLDER / "pass2_location_broad_classes.tex",
        caption=(
            "Performance for broader location categories before and "
            "after RAG refinement."
        ),
        label="tab:pass2_location_broad_classes",
        headers=[
            "Dataset / category",
            "Pre precision", "Pre recall", "Pre F1",
            "Post precision", "Post recall", "Post F1",
            "Support",
        ],
        rows=[
            [
                f"{row['test_set']}: {row['category']}",
                *[
                    f"{row[f'{stage}_{metric}']:.3f}"
                    for stage in STAGES
                    for metric in ("precision", "recall", "f1")
                ],
                row["support"],
            ]
            for row in location_rows
        ],
        note=(
            "Mine facilities / site locations combines broad mine or plant "
            "sites, pits, tailings facilities, waste rock facilities and "
            "permitted discharge sites. Seepage remains separate. "
            "Unknown and not applicable are combined. Support is the "
            "number of gold labels. Undefined precision, recall or F1 "
            "is assigned zero. Unrecognized location predictions are grouped with unknown / not applicable."
        ),
    )

    # --------------------------------------------------------
    # Overleaf: overall location table
    # --------------------------------------------------------

    save_table(
        FOLDER / "pass2_location_broad_summary.tex",
        caption=(
            "Overall performance for broader location categories "
            "before and after RAG refinement."
        ),
        label="tab:pass2_location_broad_summary",
        headers=[
            "Dataset", "N",
            "Pre accuracy", "Pre macro-F1",
            "Post accuracy", "Post macro-F1",
        ],
        rows=[
            [
                row["test_set"],
                row["n"],
                *[
                    f"{row[f'{stage}_{metric}']:.3f}"
                    for stage in STAGES
                    for metric in ("accuracy", "macro_f1")
                ],
            ]
            for row in location_summary
        ],
        note=(
            "Within each dataset, macro-F1 uses the same union of categories "
            "observed in gold, pre-RAG and post-RAG labels. Predicted-only "
            "categories are included, with undefined scores assigned zero. "
            "These broader-category results supplement the detailed taxonomy."
        ),
    )

    print(f"\nSaved tables and audit CSV in:\n{FOLDER}")

    if unexpected:
        print("\nWARNING: unmapped location predictions retained as errors:")
        for dataset, task, stage, label in unexpected:
            print(f"  {dataset}, task {task}, {stage}: {label!r}")

    print("\nDone.")


if __name__ == "__main__":
    main()