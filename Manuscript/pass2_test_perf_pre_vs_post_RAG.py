from pathlib import Path
from collections import defaultdict
import csv

from sklearn.metrics import accuracy_score, f1_score


# =========================================================
# Paths
# =========================================================

ROOT = Path("/home/EAWAG/faurejul/GWF_NLP_Code")
FOLDER = ROOT / "Manuscript" / "Tables"

INPUT = FOLDER / "pass2_test_comparison_rows_grouped.csv"

OUTPUT_CSV = FOLDER / "pass2_rag_comparison.csv"
OUTPUT_TEX = FOLDER / "pass2_rag_comparison.tex"

DATASETS = {
    "HVC": 68,
    "All BC mines": 146,
    "Cadia": 100,
}

FIELDS = {
    "environment_or_facility_location": "Location",
    "source_context": "Source context",
}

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


# =========================================================
# Label mappings
# =========================================================

def normalize(value):
    value = " ".join(str(value or "").split()).casefold()
    return UNKNOWN if value in UNKNOWN_LABELS else value


def levels(field):
    if field == "environment_or_facility_location":
        return ["Detailed", "Broad"]
    return ["Detailed", "Broad", "Binary"]


def regroup(field, level, label, is_gold=False):
    if level == "Detailed":
        return label

    if field == "source_context":
        if label in DOWNSTREAM_LABELS:
            return "downstream of mine influence"

        if level == "Broad":
            # Other classes remain separate.
            return label

        # Binary: all remaining labels, including unknown.
        return "all other labels"

    if label in LOCATION_LOOKUP:
        return LOCATION_LOOKUP[label]

    if is_gold:
        raise ValueError(
            f"Unrecognized gold location: {label!r}. "
            "Add its intended mapping to LOCATION_GROUPS."
        )

    # Same convention as the main table:
    # unrecognized predictions become unknown for broad location only.
    return UNKNOWN


# =========================================================
# Read aligned comparisons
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
            field = row["field"].strip()

            if field not in FIELDS:
                continue

            dataset = row["test_set"].strip()
            task = row["task_id"].strip()

            if dataset not in DATASETS:
                raise ValueError(f"Unexpected dataset: {dataset!r}")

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
                    f"Blank label in {key}. "
                    "Resolve it in the upstream evaluation."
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

            task_sets.append({row["task_id"] for row in records})

        if task_sets[0] != task_sets[1]:
            raise ValueError(
                f"{dataset}: location and source-context task IDs differ."
            )

    return grouped


# =========================================================
# Metrics
# =========================================================

def evaluate(grouped):
    results = []

    for dataset in DATASETS:
        for field, field_name in FIELDS.items():
            for level in levels(field):
                mapped = {
                    stage: [
                        regroup(
                            field,
                            level,
                            row[stage],
                            is_gold=(stage == "gold"),
                        )
                        for row in grouped[(dataset, field)]
                    ]
                    for stage in ["gold", "pre", "post"]
                }

                gold = mapped["gold"]
                pre = mapped["pre"]
                post = mapped["post"]

                # Fixed class set across pre- and post-RAG.
                classes = sorted(set(gold) | set(pre) | set(post))

                pre_accuracy = accuracy_score(gold, pre)
                post_accuracy = accuracy_score(gold, post)

                pre_macro = f1_score(
                    gold,
                    pre,
                    labels=classes,
                    average="macro",
                    zero_division=0,
                )

                post_macro = f1_score(
                    gold,
                    post,
                    labels=classes,
                    average="macro",
                    zero_division=0,
                )

                corrected = sum(
                    before != actual and after == actual
                    for actual, before, after in zip(gold, pre, post)
                )

                worsened = sum(
                    before == actual and after != actual
                    for actual, before, after in zip(gold, pre, post)
                )

                results.append({
                    "Test set": dataset,
                    "Field": field_name,
                    "Classification level": level,
                    "N": len(gold),
                    "Pre accuracy": pre_accuracy,
                    "Pre macro-F1": pre_macro,
                    "Post accuracy": post_accuracy,
                    "Post macro-F1": post_macro,
                    "Change accuracy": post_accuracy - pre_accuracy,
                    "Change macro-F1": post_macro - pre_macro,
                    "Corrected by RAG": corrected,
                    "Made incorrect by RAG": worsened,
                    "Changed predictions": sum(
                        before != after
                        for before, after in zip(pre, post)
                    ),
                    "Number of scored classes": len(classes),
                    "Scored classes": " ; ".join(classes),
                })

    return results


# =========================================================
# Outputs
# =========================================================

def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def delta(value):
    if abs(value) < 0.0005:
        return "0.000"
    return f"{value:+.3f}"


def make_latex(results):
    lookup = {
        (
            row["Test set"],
            row["Field"],
            row["Classification level"],
        ): row
        for row in results
    }

    header = [
        r"\toprule",
        r"& & \multicolumn{2}{c}{Pre-RAG}"
        r" & \multicolumn{2}{c}{Post-RAG}"
        r" & \multicolumn{2}{c}{Change} \\",
        r"\cmidrule(lr){3-4}"
        r"\cmidrule(lr){5-6}"
        r"\cmidrule(lr){7-8}",
        r"Field & Level"
        r" & Acc. & Macro-F1"
        r" & Acc. & Macro-F1"
        r" & Acc. & Macro-F1 \\",
        r"\midrule",
    ]

    lines = [
        r"\begingroup",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{longtable}{@{}llrrrrrr@{}}",
        r"\caption{Location and source-context performance before "
        r"and after RAG refinement. Detailed, broad and binary "
        r"rows are alternative aggregations of the same predictions, "
        r"not separate classification runs.}",
        r"\label{tab:pass2_rag_comparison}\\",
        *header,
        r"\endfirsthead",
        *header,
        r"\endhead",
        r"\midrule",
        r"\multicolumn{8}{r}{\textit{Continued on next page}}\\",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ]

    for dataset, n in DATASETS.items():
        lines.append(
            r"\multicolumn{8}{l}{\textbf{"
            + dataset
            + f" ($n={n}$)"
            + r"}}\\*"
        )

        for field, field_name in FIELDS.items():
            field_levels = levels(field)

            for index, level in enumerate(field_levels):
                row = lookup[(dataset, field_name, level)]

                cells = [
                    field_name if index == 0 else "",
                    level,
                    f"{row['Pre accuracy']:.3f}",
                    f"{row['Pre macro-F1']:.3f}",
                    f"{row['Post accuracy']:.3f}",
                    f"{row['Post macro-F1']:.3f}",
                    delta(row["Change accuracy"]),
                    delta(row["Change macro-F1"]),
                ]

                ending = (
                    r" \\*" if index < len(field_levels) - 1 else r" \\"
                )

                lines.append(" & ".join(cells) + ending)

            lines.append(r"\addlinespace[3pt]")

        lines.append(r"\addlinespace[5pt]")

    lines.extend([
        r"\end{longtable}",
        r"\noindent\footnotesize",
        r"\textit{Notes:} Acc.\ denotes accuracy, which equals "
        r"micro-F1 for these single-label classifications. "
        r"Macro-F1 uses the same union of gold, pre-RAG and "
        r"post-RAG classes within each dataset and classification "
        r"level. Undefined class F1 scores are assigned zero. "
        r"Changes are calculated before rounding. Unknown and "
        r"not-applicable labels are merged in both gold and "
        r"predictions at every level.",
        r"\par\smallskip",
        r"\noindent "
        r"Broad location comprises surface-water bodies/seepage, "
        r"groundwater, mine facilities/site locations, and "
        r"unknown/not applicable. Mine facilities/site locations "
        r"combines broad mine or plant sites, pits, tailings "
        r"facilities, waste rock/waste dumps and permitted "
        r"discharge sites. Unrecognized location predictions "
        r"are grouped with unknown/not applicable only for "
        r"broad scoring.",
        r"\par\smallskip",
        r"\noindent "
        r"Broad source context merges downstream of tailings, "
        r"waste rock, both, and unspecified mine influence, "
        r"retaining other classes separately. Binary source "
        r"context compares downstream of mine influence with "
        r"all other labels, including unknown/not applicable. "
        r"The latter category does not establish absence of "
        r"downstream influence. Binary macro-F1 averages over "
        r"the scored binary classes; it is not the F1 score "
        r"of the downstream class alone.",
        r"\endgroup",
    ])

    return "\n".join(lines) + "\n"


def main():
    grouped = load_data()
    results = evaluate(grouped)

    FOLDER.mkdir(parents=True, exist_ok=True)

    save_csv(OUTPUT_CSV, results)
    OUTPUT_TEX.write_text(make_latex(results), encoding="utf-8")

    print("\nSaved:")
    print(OUTPUT_CSV)
    print(OUTPUT_TEX)


if __name__ == "__main__":
    main()