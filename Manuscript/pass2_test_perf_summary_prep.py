from pathlib import Path
import json
import re

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


# =========================================================
# Settings
# =========================================================

ROOT = Path(__file__).resolve().parent.parent
OUTDIR = ROOT / "Manuscript" / "Tables"

DATASETS = [
    {
        "name": "HVC",
        "filter_gold_by_prediction_ids": True,
        "gold": (
            ROOT / "Model_dev_eval/Pass_2/HVC_labeled_sets"
            / "2026_08_25_HVC_Pass2_Labeled.json"
        ),
        "pre": ROOT / "outputs/pass2_test/pass2_results.csv",
        "post": ROOT / "outputs/pass2_test/pass2_results_afterRAG.csv",
    },
    {
        "name": "All BC mines",
        "filter_gold_by_prediction_ids": False,
        "gold": (
            ROOT / "Model_dev_eval/Pass_2/all_mines_test/labeled_set"
            / "2026_09_11_test_all_mines.json"
        ),
        "pre": ROOT / "outputs/pass2_test/all_mines/pass2_results.csv",
        "post": (
            ROOT / "outputs/pass2_test/all_mines"
            / "pass2_results_afterRAG.csv"
        ),
    },
    {
        "name": "Cadia",
        "filter_gold_by_prediction_ids": False,
        "gold": (
            ROOT / "Model_dev_eval/Pass_2/Cadia_mine_test/labeled_set"
            / "2026_09_08_all_mines_Pass2_Labeled.json"
        ),
        "pre": ROOT / "outputs/pass2_test/Cadia/pass2_results.csv",
        "post": (
            ROOT / "outputs/pass2_test/Cadia"
            / "pass2_results_afterRAG.csv"
        ),
    },
]

FIELDS = {
    "measurement_type": "Measurement type",
    "sample_medium": "Sample medium",
    "environment_or_facility_location": "Location",
    "source_context": "Source context",
    "seasonality": "Seasonality",
    "year_of_concern": "Year of concern",
}

GROUPED_LABEL = "unknown / not applicable"

LABELS_TO_GROUP = {
    "unknown",
    "unknown / needs rag",
    "not applicable",
    GROUPED_LABEL,
}


# =========================================================
# Helpers
# =========================================================

def clean(value):
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def normalize_id(value):
    return re.sub(r"\.0+$", "", clean(value))


def normalize_label(field, value):
    value = clean(value).casefold()

    if field == "year_of_concern":
        value = re.sub(r"^(\d{4})\.0+$", r"\1", value)

    if value in LABELS_TO_GROUP:
        return GROUPED_LABEL

    return value


def input_key(data):
    return (
        clean(data.get("text")),
        clean(
            data.get("contaminant")
            or data.get("contaminant_name")
        ).casefold(),
        clean(
            data.get("concern_type")
            or data.get("concern")
        ).casefold(),
    )


def read_predictions(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)

    if df.empty:
        raise ValueError(f"Empty prediction file: {path}")

    missing = set(FIELDS) - set(df.columns)
    if missing:
        raise ValueError(
            f"{path.name}: missing columns {sorted(missing)}"
        )

    return df


def checked_task_ids(df, description):
    if "task_id" not in df.columns:
        raise ValueError(f"{description}: task_id column missing.")

    ids = df["task_id"].map(normalize_id)

    if ids.eq("").any() or ids.duplicated().any():
        raise ValueError(
            f"{description}: blank or duplicate task IDs."
        )

    return set(ids)


# =========================================================
# Gold annotations
# =========================================================

def load_gold(config, pre_df, post_df):
    tasks = json.loads(
        config["gold"].read_text(encoding="utf-8")
    )

    if not isinstance(tasks, list):
        raise ValueError("Gold JSON must contain a list of tasks.")

    # Filter HVC before reading labels from the full collection.
    if config["filter_gold_by_prediction_ids"]:
        pre_ids = checked_task_ids(pre_df, "HVC pre-RAG")
        post_ids = checked_task_ids(post_df, "HVC post-RAG")

        if pre_ids != post_ids:
            raise ValueError(
                "HVC pre-/post-RAG task IDs differ.\n"
                f"Missing from post: {sorted(pre_ids - post_ids)}\n"
                f"Extra in post: {sorted(post_ids - pre_ids)}"
            )

        tasks = [
            task for task in tasks
            if normalize_id(task["id"]) in pre_ids
        ]

        found = {normalize_id(task["id"]) for task in tasks}
        missing = pre_ids - found

        if missing:
            raise ValueError(
                f"HVC prediction tasks missing from gold: {sorted(missing)}"
            )

    if not tasks:
        raise ValueError(f"{config['name']}: no gold tasks selected.")

    records = []
    seen = set()
    defaults = {"seasonality": 0, "year_of_concern": 0}

    for task in tasks:
        tid = normalize_id(task.get("id"))

        if not tid or tid in seen:
            raise ValueError(f"Missing or duplicate gold task ID: {tid}")
        seen.add(tid)

        annotations = [
            a for a in task.get("annotations", [])
            if not a.get("was_cancelled", False) and a.get("result")
        ]

        if not annotations:
            raise ValueError(f"Task {tid}: no completed annotation.")

        annotation = max(
            annotations,
            key=lambda a: (
                a.get("updated_at") or a.get("created_at") or ""
            ),
        )

        labels = {}

        for result in annotation["result"]:
            field = result.get("from_name")
            if field not in FIELDS:
                continue

            value = result.get("value", {})
            values = value.get("choices", value.get("text", []))

            if isinstance(values, str):
                values = [values]

            if not values:
                continue

            if not isinstance(values, list) or len(values) != 1:
                raise ValueError(
                    f"Task {tid}: expected one gold label for {field}."
                )

            label = normalize_label(field, values[0])

            if field in labels and labels[field] != label:
                raise ValueError(
                    f"Task {tid}: conflicting labels for {field}."
                )

            labels[field] = label

        # Same missing-gold convention as the original evaluation.
        for field in defaults:
            if not labels.get(field):
                labels[field] = normalize_label(field, "unknown")
                defaults[field] += 1

        missing = [f for f in FIELDS if not labels.get(f)]
        if missing:
            raise ValueError(
                f"Task {tid}: missing gold labels {missing}."
            )

        records.append({
            "task_id": tid,
            "data": task.get("data", {}),
            "labels": labels,
        })

    print(f"\n{config['name']}: {len(records)} gold tasks selected.")
    print(f"Missing gold labels defaulted to unknown: {defaults}")

    return records


# =========================================================
# Align and normalize predictions
# =========================================================

def align_predictions(df, gold, description):
    rows = df.to_dict("records")
    by_id, by_input = {}, {}

    for index, row in enumerate(rows):
        tid = normalize_id(row.get("task_id"))
        if tid:
            by_id.setdefault(tid, []).append(index)

        by_input.setdefault(input_key(row), []).append(index)

    aligned = []
    used = set()

    for task in gold:
        tid = task["task_id"]
        matches = by_id.get(tid, [])

        if not matches:
            matches = by_input.get(input_key(task["data"]), [])

        if len(matches) != 1:
            raise ValueError(
                f"{description}: task {tid} has "
                f"{len(matches)} matching predictions."
            )

        index = matches[0]
        if index in used:
            raise ValueError(
                f"{description}: prediction matched multiple tasks."
            )
        used.add(index)

        row = rows[index]

        if input_key(row) != input_key(task["data"]):
            raise ValueError(
                f"{description}: input mismatch for task {tid}."
            )

        if clean(row.get("error")):
            raise ValueError(
                f"{description}: task {tid}: {row['error']}"
            )

        status = clean(row.get("rag_status")).casefold()
        if status.startswith(("error:", "invalid output:")):
            raise ValueError(f"{description}: task {tid}: {status}")

        labels = {
            field: normalize_label(field, row[field])
            for field in FIELDS
        }

        blank = [f for f in FIELDS if not labels[f]]
        if blank:
            raise ValueError(
                f"{description}: task {tid}: blank predictions {blank}."
            )

        aligned.append(labels)

    if len(used) < len(rows):
        print(
            f"{description}: ignored {len(rows) - len(used)} "
            "predictions outside the selected gold set."
        )

    return aligned


# =========================================================
# Scores
# =========================================================

def evaluate(config):
    pre_df = read_predictions(config["pre"])
    post_df = read_predictions(config["post"])

    gold = load_gold(config, pre_df, post_df)
    pre = align_predictions(pre_df, gold, f"{config['name']} pre-RAG")
    post = align_predictions(post_df, gold, f"{config['name']} post-RAG")

    n = len(gold)
    scores, comparisons = [], []

    for field, label in FIELDS.items():
        actual = [task["labels"][field] for task in gold]
        before = [row[field] for row in pre]
        after = [row[field] for row in post]

        # Same grouped class set before and after RAG.
        classes = sorted(set(actual) | set(before) | set(after))

        scores.append({
            "test_set": config["name"],
            "field": label,
            "n": n,
            "pre_accuracy": accuracy_score(actual, before),
            "post_accuracy": accuracy_score(actual, after),
            "pre_macro_f1": f1_score(
                actual, before, labels=classes,
                average="macro", zero_division=0,
            ),
            "post_macro_f1": f1_score(
                actual, after, labels=classes,
                average="macro", zero_division=0,
            ),
            "pre_correct": sum(a == b for a, b in zip(actual, before)),
            "post_correct": sum(a == b for a, b in zip(actual, after)),
            "unchanged": before == after,
            "macro_classes": json.dumps(classes),
        })

        for task, a, b, c in zip(gold, actual, before, after):
            comparisons.append({
                "test_set": config["name"],
                "task_id": task["task_id"],
                "field": field,
                "gold_grouped": a,
                "pre_grouped": b,
                "post_grouped": c,
                "pre_correct": a == b,
                "post_correct": a == c,
            })

    pre_exact = sum(
        all(task["labels"][f] == prediction[f] for f in FIELDS)
        for task, prediction in zip(gold, pre)
    )

    post_exact = sum(
        all(task["labels"][f] == prediction[f] for f in FIELDS)
        for task, prediction in zip(gold, post)
    )

    scores.append({
        "test_set": config["name"],
        "field": "All-fields exact match",
        "n": n,
        "pre_accuracy": pre_exact / n,
        "post_accuracy": post_exact / n,
        "pre_macro_f1": None,
        "post_macro_f1": None,
        "pre_correct": pre_exact,
        "post_correct": post_exact,
        "unchanged": False,
        "macro_classes": "",
    })

    for row in scores:
        row["change_accuracy"] = (
            row["post_accuracy"] - row["pre_accuracy"]
        )
        row["change_macro_f1"] = (
            row["post_macro_f1"] - row["pre_macro_f1"]
            if row["pre_macro_f1"] is not None else None
        )

    return scores, comparisons


# =========================================================
# Overleaf table
# =========================================================

def delta(value):
    return "0.000" if abs(value) < 0.0005 else f"{value:+.3f}"


def make_latex(scores):
    header = r"""
\toprule
& \multicolumn{2}{c}{\textbf{Pre-RAG}}
& \multicolumn{2}{c}{\textbf{Post-RAG}}
& \multicolumn{2}{c}{\textbf{Change}} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
\textbf{Field}
& \textbf{Accuracy} & \textbf{Macro F1}
& \textbf{Accuracy} & \textbf{Macro F1}
& \textbf{Accuracy} & \textbf{Macro F1} \\
\midrule
"""

    lines = [
        r"\begingroup",
        r"\small",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{longtable}{@{}p{0.27\textwidth}rrrrrr@{}}",
        (
            r"\caption{Pass~2 performance before and after RAG "
            r"refinement using grouped unknown and not-applicable "
            r"classes, for HVC, all BC mines, and Cadia.}"
        ),
        r"\label{tab:pass2_test_performance_all_grouped}\\",
        header,
        r"\endfirsthead",
        header,
        r"\endhead",
        r"\midrule",
        r"\multicolumn{7}{r}{\textit{Continued on next page}}\\",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ]

    for config in DATASETS:
        rows = [r for r in scores if r["test_set"] == config["name"]]
        n = rows[0]["n"]

        lines.append(
            rf"\multicolumn{{7}}{{l}}{{"
            rf"\textbf{{{config['name']} ($n={n}$)}}}}\\*"
        )

        for row in rows:
            if row["field"] == "All-fields exact match":
                lines.append(r"\addlinespace")
                lines.append(
                    r"All-fields exact\newline match"
                    + f" & {row['pre_accuracy']:.3f}"
                    + rf"\,({row['pre_correct']}/{n}) & --"
                    + f" & {row['post_accuracy']:.3f}"
                    + rf"\,({row['post_correct']}/{n}) & --"
                    + f" & {delta(row['change_accuracy'])}"
                    + r" & -- \\"
                )
                continue

            line = (
                f"{row['field']}"
                f" & {row['pre_accuracy']:.3f}"
                f" & {row['pre_macro_f1']:.3f}"
            )

            if row["unchanged"]:
                line += (
                    r" & \multicolumn{2}{c}{Unchanged}"
                    r" & \multicolumn{2}{c}{--} \\"
                )
            else:
                line += (
                    f" & {row['post_accuracy']:.3f}"
                    f" & {row['post_macro_f1']:.3f}"
                    f" & {delta(row['change_accuracy'])}"
                    f" & {delta(row['change_macro_f1'])}"
                    + r" \\"
                )

            lines.append(line)

        lines.append(r"\addlinespace[8pt]")

    lines.extend([
        r"\end{longtable}",
        r"\noindent\footnotesize",
        (
            r"\textit{Notes:} Unknown, unknown / needs RAG, and "
            r"not applicable are merged in both gold and predicted "
            r"labels across all six fields. Missing gold seasonality "
            r"and year-of-concern annotations are treated as unknown "
            r"before grouping. HVC gold tasks are selected using "
            r"prediction task IDs; pre- and post-RAG IDs must match. "
            r"Macro-F1 uses the same class set before and after RAG, "
            r"defined by the union of grouped gold and predicted "
            r"classes for each field and dataset. Undefined class "
            r"F1 scores are assigned zero. All-fields exact match "
            r"is calculated after grouping. Unchanged indicates "
            r"identical grouped predictions. Changes are calculated "
            r"before rounding."
        ),
        r"\endgroup",
    ])

    return "\n".join(lines) + "\n"


# =========================================================
# Run
# =========================================================

def main():
    for config in DATASETS:
        for key in ["gold", "pre", "post"]:
            if not config[key].is_file():
                raise FileNotFoundError(
                    f"{config['name']} {key}: {config[key]}"
                )

    scores, comparisons = [], []

    for config in DATASETS:
        dataset_scores, dataset_comparisons = evaluate(config)
        scores.extend(dataset_scores)
        comparisons.extend(dataset_comparisons)

    OUTDIR.mkdir(parents=True, exist_ok=True)

    score_path = OUTDIR / "pass2_test_performance_all_grouped.csv"
    detail_path = OUTDIR / "pass2_test_comparison_rows_grouped.csv"
    tex_path = OUTDIR / "pass2_test_performance_all_grouped.tex"

    pd.DataFrame(scores).to_csv(score_path, index=False)
    pd.DataFrame(comparisons).to_csv(detail_path, index=False)
    tex_path.write_text(make_latex(scores), encoding="utf-8")

    print("\nSaved:")
    print(score_path)
    print(detail_path)
    print(tex_path)


if __name__ == "__main__":
    main()