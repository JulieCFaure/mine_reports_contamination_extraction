from pathlib import Path
from collections import defaultdict
import csv
import json

from sklearn.metrics import accuracy_score, f1_score


# =========================================================
# Paths
# =========================================================

ROOT = Path("/home/EAWAG/faurejul/GWF_NLP_Code")
FOLDER = ROOT / "Manuscript" / "Tables"

INPUT = FOLDER / "pass2_test_comparison_rows_grouped.csv"
OUTPUT_CSV = FOLDER / "pass2_main_postrag.csv"
OUTPUT_TEX = FOLDER / "pass2_main_postrag.tex"
OUTPUT_AUDIT = FOLDER / "pass2_main_postrag_audit.csv"

DATASETS = {
    "HVC": 68,
    "All BC mines": 146,
    "Cadia": 100,
}

FIELDS = {
    "measurement_type": "Measurement type",
    "sample_medium": "Sample medium",
    "environment_or_facility_location": "Location",
    "source_context": "Source context",
    "seasonality": "Seasonality",
    "year_of_concern": "Year of concern",
}


# =========================================================
# Category mappings
# =========================================================

UNKNOWN = "unknown / not applicable"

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
    UNKNOWN: {UNKNOWN},
}

LOCATION_LOOKUP = {
    label: group
    for group, labels in LOCATION_GROUPS.items()
    for label in labels
}


def normalize(value):
    value = " ".join(str(value or "").split()).casefold()
    return UNKNOWN if value in UNKNOWN_LABELS else value


def classification_levels(field):
    if field == "environment_or_facility_location":
        return ["Detailed", "Broad"]
    if field == "source_context":
        return ["Detailed", "Broad", "Binary"]
    return ["Original"]


def regroup(field, level, label, is_gold):
    if level in {"Original", "Detailed"}:
        return label

    if field == "source_context":
        if label in DOWNSTREAM_LABELS:
            return "downstream of mine influence"

        if level == "Broad":
            # Preserve near, upstream, unknown, etc. separately.
            return label

        return "all other labels"

    if field == "environment_or_facility_location":
        if label in LOCATION_LOOKUP:
            return LOCATION_LOOKUP[label]

        if is_gold:
            raise ValueError(
                f"Unrecognized gold location: {label!r}. "
                "Add its intended mapping to LOCATION_GROUPS."
            )

        # Preserve your existing broad-location convention.
        # Detailed scoring retains the original prediction.
        return UNKNOWN

    raise ValueError(f"Unexpected grouping: {field}, {level}")


# =========================================================
# Read saved aligned comparisons
# =========================================================

def load_data():
    if not INPUT.is_file():
        raise FileNotFoundError(
            f"Missing input:\n{INPUT}\n"
            "Run your existing grouped Pass 2 evaluator first."
        )

    grouped = defaultdict(list)
    seen = set()

    with INPUT.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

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
            raise ValueError(f"Missing columns: {sorted(missing)}")

        for row in reader:
            dataset = row["test_set"].strip()
            field = row["field"].strip()
            task = row["task_id"].strip()

            if dataset not in DATASETS:
                raise ValueError(f"Unexpected dataset: {dataset!r}")
            if field not in FIELDS:
                raise ValueError(f"Unexpected field: {field!r}")

            key = (dataset, field, task)
            if not task or key in seen:
                raise ValueError(f"Blank or duplicate task: {key}")
            seen.add(key)

            labels = {
                stage: normalize(row[f"{stage}_grouped"])
                for stage in ["gold", "pre", "post"]
            }

            if any(not value for value in labels.values()):
                raise ValueError(
                    f"Blank label in {key}. Resolve it in the "
                    "upstream evaluation; no rows are dropped here."
                )

            grouped[(dataset, field)].append({
                "task_id": task,
                **labels,
            })

    for dataset, expected_n in DATASETS.items():
        task_sets = []

        for field in FIELDS:
            records = grouped[(dataset, field)]

            if len(records) != expected_n:
                raise ValueError(
                    f"{dataset}, {field}: expected {expected_n} "
                    f"items, found {len(records)}."
                )

            task_sets.append({r["task_id"] for r in records})

        if any(ids != task_sets[0] for ids in task_sets[1:]):
            raise ValueError(
                f"{dataset}: task IDs differ across fields."
            )

    return grouped


# =========================================================
# Calculate post-RAG performance
# =========================================================

def evaluate(grouped):
    results = []
    audit = []

    for field, field_name in FIELDS.items():
        for level in classification_levels(field):
            for dataset in DATASETS:
                mapped = {"gold": [], "pre": [], "post": []}

                for record in grouped[(dataset, field)]:
                    audit_row = {
                        "Test set": dataset,
                        "Task ID": record["task_id"],
                        "Field": field_name,
                        "Classification level": level,
                    }

                    for stage in mapped:
                        original = record[stage]
                        scored = regroup(
                            field,
                            level,
                            original,
                            is_gold=(stage == "gold"),
                        )

                        mapped[stage].append(scored)
                        audit_row[f"{stage} input"] = original
                        audit_row[f"{stage} scored"] = scored

                    audit.append(audit_row)

                # Preserve the class-set convention in your
                # existing pre-/post-RAG evaluation.
                classes = sorted(
                    set(mapped["gold"])
                    | set(mapped["pre"])
                    | set(mapped["post"])
                )

                results.append({
                    "Test set": dataset,
                    "Field": field_name,
                    "Classification level": level,
                    "N": len(mapped["gold"]),
                    "Post-RAG accuracy": accuracy_score(
                        mapped["gold"], mapped["post"]
                    ),
                    "Post-RAG macro-F1": f1_score(
                        mapped["gold"],
                        mapped["post"],
                        labels=classes,
                        average="macro",
                        zero_division=0,
                    ),
                    "Scored classes": json.dumps(classes),
                })

    return results, audit


# =========================================================
# Save CSV and Overleaf table
# =========================================================

def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_latex(results):
    lookup = {
        (
            row["Test set"],
            row["Field"],
            row["Classification level"],
        ): row
        for row in results
    }

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Characterization Pass performance after RAG "
        r"refinement. Detailed, broad and binary rows are alternative "
        r"aggregations of the same predictions, not separate "
        r"classification runs.}",
        r"\label{tab:pass2_main_postrag}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"& & \multicolumn{2}{c}{HVC ($n=68$)}"
        r" & \multicolumn{2}{c}{All BC mines ($n=146$)}"
        r" & \multicolumn{2}{c}{Cadia ($n=100$)} \\",
        r"\cmidrule(lr){3-4}"
        r"\cmidrule(lr){5-6}"
        r"\cmidrule(lr){7-8}",
        r"Field & Classification level"
        r" & Accuracy & Macro-F1"
        r" & Accuracy & Macro-F1"
        r" & Accuracy & Macro-F1 \\",
        r"\midrule",
    ]

    display_levels = {
        "Original": "--",
        "Detailed": "Detailed",
        "Broad": "Broad",
        "Binary": "Downstream vs.\ all other",
    }

    for field, field_name in FIELDS.items():
        for index, level in enumerate(classification_levels(field)):
            cells = [
                field_name if index == 0 else "",
                display_levels[level],
            ]

            for dataset in DATASETS:
                row = lookup[(dataset, field_name, level)]
                cells.extend([
                    f"{row['Post-RAG accuracy']:.3f}",
                    f"{row['Post-RAG macro-F1']:.3f}",
                ])

            lines.append(" & ".join(cells) + r" \\")

        lines.append(r"\addlinespace[3pt]")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\par\smallskip",
        r"\begin{minipage}{\textwidth}",
        r"\footnotesize",
        r"\textit{Notes:} Accuracy equals micro-F1 for these "
        r"single-label classifications. Macro-F1 uses the union "
        r"of gold, pre-RAG and post-RAG classes within each dataset "
        r"and classification level, consistent with the pre/post "
        r"evaluation. Undefined class F1 scores are assigned zero. "
        r"Unknown and not-applicable labels are merged at every "
        r"classification level. Missing gold seasonality and year "
        r"labels follow the upstream evaluator's unknown-label "
        r"convention.",
        r"\par\smallskip",
        r"Broad location comprises surface-water bodies/seepage, "
        r"groundwater, mine facilities/site locations, and "
        r"unknown/not applicable. Mine facilities/site locations "
        r"combines broad mine or plant sites, pits, tailings "
        r"facilities, waste rock/waste dumps and permitted "
        r"discharge sites. Unrecognized location predictions are "
        r"grouped with unknown/not applicable only for broad "
        r"scoring; detailed scoring retains the original labels.",
        r"\par\smallskip",
        r"Broad source context merges downstream of tailings, "
        r"waste rock, both, and unspecified mine influence into "
        r"one downstream category, retaining other classes "
        r"separately. Binary source context additionally combines "
        r"all remaining labels, including unknown/not applicable, "
        r"into ``all other labels''. This does not establish "
        r"absence of downstream influence.",
        r"\end{minipage}",
        r"\end{table}",
    ])

    return "\n".join(lines) + "\n"


def main():
    grouped = load_data()
    results, audit = evaluate(grouped)

    FOLDER.mkdir(parents=True, exist_ok=True)

    save_csv(OUTPUT_CSV, results)
    save_csv(OUTPUT_AUDIT, audit)
    OUTPUT_TEX.write_text(make_latex(results), encoding="utf-8")

    print("\nSaved:")
    print(OUTPUT_CSV)
    print(OUTPUT_TEX)
    print(OUTPUT_AUDIT)


if __name__ == "__main__":
    main()