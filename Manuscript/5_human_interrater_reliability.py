"""Run: python3 compare_annotations.py — no extra packages needed."""

import csv

import json

from collections import Counter

from itertools import combinations

from pathlib import Path



# Human annotations and model predictions are in separate folders.

PROJECT = Path.home() / "GWF_NLP_Code"

FOLDER = PROJECT / "Model_dev_eval/Pass_2/human_perf_test"

MODEL_FOLDER = PROJECT / "outputs/pass2_test/human_perf_test"

OUTPUT_FOLDER = PROJECT / "Manuscript/Tables/agreement_results"

MODEL_FILES = {
    "LLM pre-RAG": MODEL_FOLDER / "pass2_results.csv",
    "LLM post-RAG": MODEL_FOLDER / "pass2_results_afterRAG.csv",
    "LLM human context": MODEL_FOLDER / "pass2_results_human_context.csv",
}

FILES = {

    "Julie": "julie_project-17-at-2026-10-05-16-37-341791b0.json",

    "Saeed": "saeed-pass-2-human-performance-testing-at-2026-08-27-13-06-9e9c2d91.json",

    "Lukas": "lukas-pass-2-human-performance-testing-at-2026-08-27-13-10-4ca41bbb.json",

    "Marc": "marc-pass-2-human-performance-testing-at-2026-08-27-13-04-080cff3d.json",

}

FIELDS = [

    "measurement_type", "sample_medium", "environment_or_facility_location",

    "source_context", "seasonality", "year_of_concern",

]

KEY_FIELDS = ("pdf_name", "chunk_id", "contaminant", "concern_type")

# Values are CSV column names. Edit them if your prediction headers differ.

LLM_COLUMNS = {field: field for field in (*KEY_FIELDS, *FIELDS)}





def normalize(value):

    return " ".join(str(value or "").split()).lower()





def save_csv(filename, rows, columns):

    with (OUTPUT_FOLDER / filename).open("w", newline="", encoding="utf-8-sig") as f:

        writer = csv.DictWriter(f, fieldnames=columns)

        writer.writeheader()

        writer.writerows(rows)





def load_labels(filename):

    path = FOLDER / filename

    # Also accept filenames with a browser download suffix.

    if not path.exists():

        for suffix in ("(1)", " (1)"):

            candidate = path.with_name(path.stem + suffix + path.suffix)

            if candidate.exists():

                path = candidate

                break

    tasks = json.loads(path.read_text(encoding="utf-8"))

    labels, source_data, annotated = {}, {}, set()

    for task in tasks:

        data = task["data"]

        key = tuple(str(data[k]).strip() for k in

                    ("pdf_name", "chunk_id", "contaminant", "concern_type"))

        if key in labels:

            raise ValueError(f"Duplicate item in {filename}: {key}")

        labels[key] = {}

        source_data[key] = {**data, "reference_task_id": task.get("id")}

        annotations = [a for a in task.get("annotations", [])

                       if not a.get("was_cancelled", False)]

        if len(annotations) > 1:

            raise ValueError(f"Multiple annotations for task {task['id']}")

        if not annotations:

            continue

        annotated.add(key)
        for result in annotations[0].get("result", []):

            field = result["from_name"]

            if field not in FIELDS:

                continue

            choices = result.get("value", {}).get("choices", [])

            if len(choices) > 1 or field in labels[key]:

                raise ValueError(f"Expected one label for {field}, task {task['id']}")

            if choices:

                value = str(choices[0])

                if normalize(value):

                    labels[key][field] = value

    return labels, source_data, annotated





def load_llm(filename):

    labels, source_rows = {}, {}

    with Path(filename).expanduser().open(newline="", encoding="utf-8-sig") as f:

        reader = csv.DictReader(f)

        missing = set(LLM_COLUMNS.values()) - set(reader.fieldnames or [])

        if missing:

            raise ValueError(f"{filename}: missing columns {sorted(missing)}. "

                             f"Available columns: {reader.fieldnames}. Edit LLM_COLUMNS.")

        for row in reader:

            key = tuple((row[LLM_COLUMNS[k]] or "").strip() for k in KEY_FIELDS)

            if not all(key):

                raise ValueError("LLM row has a missing PDF/chunk/contaminant/concern identifier.")

            if key in labels:

                raise ValueError(f"{filename}: duplicate LLM item: {key}")

            labels[key] = {}

            source_rows[key] = row

            for field in FIELDS:

                value = row[LLM_COLUMNS[field]] or ""

                if normalize(value):

                    labels[key][field] = value

    return labels, source_rows





def save_disagreements(labels, sample, reference_data, model_rows, complete_by_field):

    """Keep original label text; flag missing responses and possible naming changes."""

    # Review suggestions only: these do NOT change labels or agreement scores.

    possible_renames = {

        ("environment_or_facility_location", frozenset(("unknown / needs rag", "unknown"))),

        ("source_context", frozenset(("unknown / needs rag", "unknown"))),

        ("environment_or_facility_location", frozenset(("tailings pond", "tailings facility"))),

        ("environment_or_facility_location", frozenset(("pit lake", "pit"))),

        ("environment_or_facility_location", frozenset(("broad plant site / pit site", "broad mine site / plant site"))),

    }

    columns = ["Model", "Field", "Status", "Julie label", "LLM label", "Review note",

               "Included in agreement table", *KEY_FIELDS, "reference_task_id",

               "year_pdf", "text", "evidence", "context", "LLM CSV row (JSON)"]

    disagreements, summary = [], Counter()

    for model in MODEL_FILES:

        for key in sorted(sample):

            for field in FIELDS:

                julie = labels["Julie"][key].get(field, "")

                predicted = labels[model].get(key, {}).get(field, "")

                if key not in labels[model]:

                    status = "Model item absent"

                elif not julie or not predicted:

                    status = ("Both missing" if not julie and not predicted else

                              "Julie missing" if not julie else "LLM missing")

                elif normalize(julie) == normalize(predicted):

                    continue

                else:

                    status = "Different labels"

                note = ""

                if (field, frozenset((normalize(julie), normalize(predicted)))) in possible_renames:

                    note = "Possible category rename or change in scope; check both codebooks"

                included = key in complete_by_field[field]

                summary[(model, field, status, julie, predicted, note, included)] += 1

                source = reference_data[key]

                disagreements.append({

                    "Model": model, "Field": field, "Status": status,

                    "Julie label": julie, "LLM label": predicted, "Review note": note,

                    "Included in agreement table": included, **dict(zip(KEY_FIELDS, key)),

                    **{col: source.get(col, "") for col in

                       ("reference_task_id", "year_pdf", "text", "evidence", "context")},

                    "LLM CSV row (JSON)": json.dumps(model_rows[model].get(key, {}), ensure_ascii=False),

                })

    save_csv("disagreements.csv", disagreements, columns)

    summary_columns = columns[:7] + ["N"]

    save_csv("disagreement_summary.csv", [dict(zip(summary_columns, (*key, n)))

             for key, n in summary.most_common()], summary_columns)



    # Observed responses, not the complete menu of options offered to annotators.

    inventory = []

    for coder, items in labels.items():

        for field in FIELDS:

            full = Counter(item.get(field, "") for item in items.values())

            sampled = Counter(items[k].get(field, "") for k in sample if k in items)

            for value in sorted(full):

                inventory.append({"Coder": coder, "Field": field, "Label": value,

                                  "Response status": "Selected label" if value else "Missing label",

                                  "N in human sample": sampled[value], "N in full file": full[value]})

            missing_items = len(sample - set(items))

            if missing_items:

                inventory.append({"Coder": coder, "Field": field, "Label": "",

                                  "Response status": "Item absent", "N in human sample": missing_items,

                                  "N in full file": 0})

    save_csv("label_inventory.csv", inventory,

             ["Coder", "Field", "Label", "Response status", "N in human sample", "N in full file"])






# Sensitivity analysis only: original labels and original tables stay unchanged.
MERGED_LABEL = "unknown / not applicable / uncoded"
MERGE_VALUES = {
    "", "unknown", "unknown / needs rag", "unknown/needs rag",
    "not applicable", "non applicable", "not_applicable", "n/a", "na",
    "no code", "no_code", "uncoded", "missing", "not coded",
}


def merged_label(value):
    value = normalize(value)
    return MERGED_LABEL if value in MERGE_VALUES else value


def save_merged_agreement(labels, sample, human_sample_n):
    rows = []
    for field in FIELDS:
        for a, b in combinations(labels, 2):
            pairs = [(merged_label(labels[a][k].get(field, "")),
                      merged_label(labels[b][k].get(field, "")))
                     for k in sorted(sample)]
            n = len(pairs)
            matches = sum(x == y for x, y in pairs)
            agreement, kappa = "", ""
            if n:
                observed = matches / n
                ca = Counter(x for x, y in pairs)
                cb = Counter(y for x, y in pairs)
                expected = sum(ca[c] * cb[c] for c in ca) / n**2
                agreement = round(100 * observed, 1)
                if expected < 1:
                    kappa = round((observed - expected) / (1 - expected), 3)
            rows.append({
                "Field": field, "Comparison": f"{a} vs {b}",
                "Human sample N": human_sample_n, "N": n, "Matches": matches,
                "Agreement (%)": agreement, "Cohen kappa": kappa,
                "Merged category": MERGED_LABEL,
                "A merged-category N": sum(x == MERGED_LABEL for x, y in pairs),
                "B merged-category N": sum(y == MERGED_LABEL for x, y in pairs),
            })
    save_csv("agreement_table_merged.csv", rows, list(rows[0]))

def save_binary_source_agreement(labels, sample, human_sample_n):
    downstream = {
        "downstream of tailings",
        "downstream of waste rock",
        "downstream of both tailings and waste rock",
        "downstream of unspecified mine influence",
    }

    rows = []

    for a, b in combinations(labels, 2):
        # First coder is the reference for precision and recall.
        pairs = [
            (
                normalize(labels[a][k].get("source_context", "")) in downstream,
                normalize(labels[b][k].get("source_context", "")) in downstream,
            )
            for k in sorted(sample)
        ]

        n = len(pairs)
        tp = sum(x and y for x, y in pairs)
        tn = sum(not x and not y for x, y in pairs)
        fp = sum(not x and y for x, y in pairs)
        fn = sum(x and not y for x, y in pairs)

        agreement = ""
        kappa = ""
        precision = ""
        recall = ""
        f1 = ""

        if n:
            observed = (tp + tn) / n
            expected = (
                (tp + fn) * (tp + fp)
                + (tn + fp) * (tn + fn)
            ) / n**2

            agreement = round(100 * observed, 1)

            if expected < 1:
                kappa = round(
                    (observed - expected) / (1 - expected), 3
                )

            precision = round(tp / (tp + fp), 3) if tp + fp else 0.0
            recall = round(tp / (tp + fn), 3) if tp + fn else 0.0
            f1 = (
                round(2 * tp / (2 * tp + fp + fn), 3)
                if 2 * tp + fp + fn else 0.0
            )

        rows.append({
            "Field": "source_context_binary",
            "Comparison": f"{a} vs {b}",
            "Reference": a,
            "Compared coder": b,
            "Human sample N": human_sample_n,
            "N": n,
            "Matches": tp + tn,
            "Agreement (%)": agreement,
            "Cohen kappa": kappa,
            "Precision (downstream)": precision,
            "Recall (downstream)": recall,
            "F1 (downstream)": f1,
            "TP": tp,
            "TN": tn,
            "FP": fp,
            "FN": fn,
        })

    save_csv(
        "agreement_table_downstream_binary.csv",
        rows,
        list(rows[0]),
    )

def save_broad_agreement(labels, sample, human_sample_n):
    downstream = {
        "downstream of tailings",
        "downstream of waste rock",
        "downstream of both tailings and waste rock",
        "downstream of unspecified mine influence",
    }

    location_groups = {
        "surface-water bodies / seepage": {
            "creek or river or lake",
            "seepage",
        },
        "groundwater": {
            "groundwater / monitoring well",
        },
        "mine facilities / site locations": {
            "broad mine site / plant site",
            "pit",
            "tailings facility",
            "waste rock / waste dumps",
            "permitted discharge site",
        },
    }

    location_lookup = {
        label: group
        for group, members in location_groups.items()
        for label in members
    }

    # Also recognize already-normalized unknown labels.
    unknown_values = MERGE_VALUES | {
        MERGED_LABEL,
        "unknown / not applicable",
        "unknown_or_not_applicable",
    }

    specifications = [
        (
            "environment_or_facility_location",
            "environment_or_facility_location_broad",
        ),
        ("source_context", "source_context_broad"),
    ]

    rows = []
    audit = []
    unexpected = Counter()

    for original_field, output_field in specifications:
        grouped_labels = {}

        for coder in labels:
            grouped_labels[coder] = {}

            for key in sorted(sample):
                original = labels[coder][key].get(original_field, "")
                value = normalize(original)
                mapping_note = ""

                if value in unknown_values:
                    broad = MERGED_LABEL

                elif original_field == "source_context":
                    # Merge downstream classes; retain others separately.
                    broad = (
                        "downstream of mine influence"
                        if value in downstream else value
                    )

                elif value in location_lookup:
                    broad = location_lookup[value]

                else:
                    # Match the broad-location fallback convention.
                    # Apply the same rule to EVERY coder, including Julie.
                    broad = MERGED_LABEL
                    mapping_note = (
                        "Unrecognized location mapped to unknown; "
                        "review the original label"
                    )
                    unexpected[(coder, original)] += 1

                grouped_labels[coder][key] = broad

                audit.append({
                    "Coder": coder,
                    "Field": output_field,
                    **dict(zip(KEY_FIELDS, key)),
                    "Original label": original,
                    "Broad label": broad,
                    "Mapping note": mapping_note,
                })

        for a, b in combinations(labels, 2):
            pairs = [
                (
                    grouped_labels[a][key],
                    grouped_labels[b][key],
                )
                for key in sorted(sample)
            ]

            n = len(pairs)
            matches = sum(x == y for x, y in pairs)
            agreement = ""
            kappa = ""

            if n:
                observed = matches / n
                count_a = Counter(x for x, y in pairs)
                count_b = Counter(y for x, y in pairs)

                expected = sum(
                    count_a[value] * count_b[value]
                    for value in count_a
                ) / (n * n)

                agreement = round(100 * observed, 1)

                if expected < 1:
                    kappa = round(
                        (observed - expected) / (1 - expected),
                        3,
                    )

            rows.append({
                "Field": output_field,
                "Comparison": f"{a} vs {b}",
                "Human sample N": human_sample_n,
                "N": n,
                "Matches": matches,
                "Agreement (%)": agreement,
                "Cohen kappa": kappa,
                "Merged category": MERGED_LABEL,
                "A merged-category N": sum(
                    x == MERGED_LABEL for x, y in pairs
                ),
                "B merged-category N": sum(
                    y == MERGED_LABEL for x, y in pairs
                ),
            })

    save_csv(
        "agreement_table_broad.csv",
        rows,
        list(rows[0]),
    )

    save_csv(
        "agreement_broad_label_audit.csv",
        audit,
        list(audit[0]),
    )

    print("\nSaved broad-category agreement and label audit.")

    if unexpected:
        print("\nReview these unrecognized location labels:")
        for (coder, label), count in sorted(unexpected.items()):
            print(f"  {coder}: {label!r} ({count} items)")

def main():

    loaded = {name: load_labels(filename) for name, filename in FILES.items()}

    labels = {name: value[0] for name, value in loaded.items()}

    reference_data = loaded["Julie"][1]

    model_rows = {}

    human_shared = set.intersection(*(set(data) for data in labels.values()))

    for name, filename in MODEL_FILES.items():

        labels[name], model_rows[name] = load_llm(filename)

        matched = human_shared & set(labels[name])

        print(f"{name}: matched {len(matched)}/{len(human_shared)} human sample items.")

        if not any(labels[name][k] for k in matched):

            raise ValueError(f"{name}: no populated predictions for matched items.")

    # Task IDs differ between projects; match the underlying items instead.

    shared = set.intersection(*(set(data) for data in labels.values()))

    if not shared:

        raise ValueError("No matching items found between the files.")

    print(f"Comparing all humans and both model versions on {len(shared)} shared items.")

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    rows, complete_by_field = [], {}

    for field in FIELDS:

        # Compare everyone on exactly the same completed items for this field.

        complete = [k for k in shared if all(field in labels[c][k] for c in labels)]

        complete_by_field[field] = set(complete)

        print(f"{field}: {len(complete)}/{len(human_shared)} complete items")

        for a, b in combinations(labels, 2):

            pairs = [(normalize(labels[a][k][field]), normalize(labels[b][k][field])) for k in complete]

            n = len(pairs)

            matches = sum(x == y for x, y in pairs)

            agreement, kappa = "", ""

            if n:

                observed = matches / n

                ca = Counter(x for x, y in pairs)

                cb = Counter(y for x, y in pairs)

                expected = sum(ca[c] * cb[c] for c in ca) / n**2

                agreement = round(100 * observed, 1)

                if expected < 1:

                    kappa = round((observed - expected) / (1 - expected), 3)

            rows.append({"Field": field, "Comparison": f"{a} vs {b}",

                         "Human sample N": len(human_shared),

                         "N": n, "Matches": matches,

                         "Agreement (%)": agreement, "Cohen kappa": kappa})

    save_csv("agreement_table.csv", rows, list(rows[0]))

    save_disagreements(labels, human_shared, reference_data, model_rows, complete_by_field)

    # Only field omissions in valid annotations are merged. Entirely absent
    # or cancelled human annotations and absent model rows are not answers.
    # Treat absent/cancelled human annotations as unknown for this analysis.
    merged_sample = shared
    print("\n=== Items excluded from the merged analysis ===")

    for key in sorted(human_shared - merged_sample):
        print("\nTask:", reference_data[key].get("reference_task_id"))
        print("PDF / chunk / contaminant / concern:", key)

        for coder, data in loaded.items():
            if key not in data[2]:
                print(f"  {coder}: no valid annotation (absent or cancelled)")

        for model in MODEL_FILES:
            if key not in labels[model]:
                print(f"  {model}: item missing from prediction CSV")

    save_merged_agreement(labels, merged_sample, len(human_shared))
    save_binary_source_agreement(
        labels,
        merged_sample,
        len(human_shared),
    )
    save_broad_agreement(
        labels,
        merged_sample,
        len(human_shared),
    )
    print(f"DONE. Saved five tables in: {OUTPUT_FOLDER}")
    print(f"Merged table: agreement_table_merged.csv ({len(merged_sample)} items)")
    print("Merged table groups unknown, not applicable, and uncoded fields.")
    print(
        "Merged analyses include missing/cancelled annotations as unknown "
        "for items present in every file. Entirely missing items are excluded."
    )
    print("Original table: missing labels excluded; explicit unknown retained.")

    print("Agreement is on complete cases, with case/whitespace normalization only.")

    print("disagreements.csv also includes missing responses excluded from the agreement table.")

    print("label_inventory.csv shows observed selections, not all available menu options.")





if __name__ == "__main__":

    main()
