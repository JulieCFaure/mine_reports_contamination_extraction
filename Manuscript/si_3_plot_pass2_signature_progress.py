"""Plot Pass 2 accuracy and macro F1 across signature iterations.

Put this file in Model_dev_eval/Pass_2 and run:

    python plot_pass2_signature_progress.py

Outputs:
    Performance_results/signature_progress_metrics.csv
    Performance_results/signature_progress_without_rag.png
    Performance_results/signature_progress_with_rag.png
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


BASE_DIR = Path(__file__).resolve().parents[1] / "Model_dev_eval" / "Pass_2"
RESULTS_DIR = BASE_DIR / "Performance_results" / "train_iterative_runs"
RAG_RESULTS_DIR = BASE_DIR / "Performance_results" / "train_iterative_RAG_runs"
SPLITS_DIR = BASE_DIR / "HVC_split_sets"

# One result file and its corresponding gold file for each saved iteration.
# Please verify the four dated groupings against your experiment notes.
RUNS = {
    1: ("pass2_signature1_train_results.csv", "2026_04_20/train.json"),
    2: ("pass2_signature2_train_results.csv", "2026_04_20/train.json"),
    3: ("pass2_signature3_train_results.csv", "2026_04_20/train.json"),
    4: ("pass2_signature4_train_results.csv", "2026_04_20/train.json"),
    5: ("2026_07_03_pass2_results_signature5.csv", "2026_07_03_updated/train.json"),
    7: ("2026_07_03_pass2_results_signature7.csv", "2026_07_03_updated/train.json"),
    8: ("2026_07_03_pass2_results_signature8.csv", "2026_07_03_updated/train.json"),
    9: ("2026_07_03_pass2_results_signature9.csv", "2026_07_03_updated/train.json"),
    10: ("2026_07_03_pass2_results_signature10.csv", "2026_07_03_updated/train.json"),
    11: ("2026_07_03_pass2_results_signature11.csv", "2026_07_03_updated/train.json"),
    12: ("2026_07_03_pass2_results_signature12.csv", "2026_07_03_updated/train.json"),
    13: ("2026_07_03_pass2_results_signature13.csv", "2026_07_03_updated/train.json"),
    14: ("2026_07_10_pass2_results_signature14.csv", "2026_07_13_grouped_clean/train.json"),
    16: ("2026_07_10_pass2_results_signature16.csv", "2026_07_13_grouped_clean/train.json"),
    17: ("2026_07_13_pass2_results_signature17.csv", "2026_07_13_grouped_clean/train.json"),
    19: ("2026_08_24_pass2_results_signature19.csv", "2026_08_21/train.json"),
    20: ("2026_08_25_pass2_results_signature20.csv", "2026_08_25/train.json"),
}

# After-RAG result files are matched to the ORIGINAL signature ID here.
# When several K values exist, K=50 is used.
RAG_RUNS = {
    1: "2026_07_03_pass2_RAG_results_signature1.csv",
    2: "2026_07_03_pass2_RAG_results_signature2.csv",
    3: "2026_07_03_pass2_RAG_results_signature3.csv",
    4: "2026_07_07_pass2_RAG_results_signature4.csv",
    5: "2026_07_10_pass2_RAG_results_signature5.csv",
    17: "2026_07_16_pass2_sign17_RAG9_K50.csv",
}

KEY_FIELDS = ["chunk_id", "contaminant", "concern_type"]
SCORE_FIELDS = [
    "measurement_type",
    "sample_medium",
    "environment_or_facility_location",
    "source_context",
    "seasonality",
    "year_of_concern",
]

FIELD_TITLES = {
    "measurement_type": "Measurement type",
    "sample_medium": "Sample medium",
    "environment_or_facility_location": "Location",
    "source_context": "Source context",
    "seasonality": "Seasonality",
    "year_of_concern": "Year of concern",
}

# Signatures 1–4 used these older field names and stored the gold
# and predicted values together in the result CSV.
LEGACY_FIELD_MAP = {
    "measurement_type": "measurement_name",
    "environment_or_facility_location": "location_of_concern",
    "source_context": "source_context",
    "seasonality": "seasonality",
    "year_of_concern": "year_of_measurement",
}


def normalize_text(value):
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return " ".join(str(value).strip().casefold().split())


def normalize_chunk_id(value):
    value = normalize_text(value)
    try:
        return str(int(float(value)))
    except (TypeError, ValueError):
        return value


def make_key(chunk_id, contaminant, concern_type):
    return (
        normalize_chunk_id(chunk_id),
        normalize_text(contaminant),
        normalize_text(concern_type),
    )


def normalize_label(value, field):
    """Same paper-comparable normalization as the latest evaluator."""
    value = normalize_text(value)

    if field == "source_context":
        value = {
            "downstream of pit lake": "downstream of unspecified mine influence",
            "downstream of both tailings and waste rock":
                "downstream of unspecified mine influence",
        }.get(value, value)

    if field == "seasonality":
        freshet = {
            "linked to freshet",
            "freshet",
            "freshet-related",
            "freshet related",
        }
        return "linked_to_freshet" if value in freshet else "not_linked_to_freshet"

    if value in {"", "unknown", "unknown / needs rag", "not applicable"}:
        return "unknown_or_not_applicable"

    if field == "year_of_concern":
        if value == "several years (specify below)":
            return "several years"
        try:
            return str(int(float(value)))
        except (TypeError, ValueError):
            pass

    return value


def load_gold(path):
    with path.open(encoding="utf-8") as file:
        tasks = json.load(file)

    rows = []
    for task in tasks:
        annotations = [
            item for item in task.get("annotations", [])
            if not item.get("was_cancelled", False)
        ]
        if not annotations:
            continue

        labels = {}
        for result in annotations[-1].get("result", []):
            field = result.get("from_name")
            if field not in SCORE_FIELDS:
                continue
            value = result.get("value", {})
            choices = value.get("choices", [])
            text = value.get("text", [])
            labels[field] = choices[0] if choices else (text[0] if text else "")

        data = task.get("data", {})
        row = {field: data.get(field, "") for field in KEY_FIELDS}
        row.update({field: labels.get(field, "") for field in SCORE_FIELDS})
        row["_key"] = make_key(*(row[field] for field in KEY_FIELDS))
        rows.append(row)

    return pd.DataFrame(rows)


def score_legacy_run(iteration, result_name, pred):
    """Score the combined gold/prediction format used by signatures 1–4."""
    rows = []

    for field, old_name in LEGACY_FIELD_MAP.items():
        pred_name = f"pred_{old_name}"
        if old_name not in pred.columns or pred_name not in pred.columns:
            print(f"Iteration {iteration}: no legacy values for {field}; skipping field")
            continue

        y_true = pred[old_name].map(lambda x: normalize_label(x, field))
        y_pred = pred[pred_name].map(lambda x: normalize_label(x, field))
        labels = sorted(set(y_true) | set(y_pred))

        rows.append({
            "signature_id": iteration,
            "field": field,
            "accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": precision_recall_fscore_support(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )[2],
            "n": len(pred),
            "result_file": result_name,
            "gold_file": "embedded in legacy result CSV",
            "stage": "Before RAG",
        })

    print(
        f"Iteration {iteration}: legacy format; "
        "sample_medium did not yet exist and is not plotted"
    )
    return rows


def score_run(iteration, result_name, gold_name):
    result_path = RESULTS_DIR / result_name
    gold_path = SPLITS_DIR / gold_name

    if not result_path.exists():
        print(f"Skipping iteration {iteration}: missing result file")
        return []

    pred = pd.read_csv(result_path, dtype=str).fillna("")

    if "pred_measurement_name" in pred.columns:
        return score_legacy_run(iteration, result_name, pred)

    if not gold_path.exists():
        print(f"Skipping iteration {iteration}: missing gold file")
        return []

    gold = load_gold(gold_path)

    missing_columns = [
        field for field in KEY_FIELDS + SCORE_FIELDS if field not in pred.columns
    ]
    if missing_columns:
        print(f"Skipping iteration {iteration}: missing columns {missing_columns}")
        return []

    pred["_key"] = pred.apply(
        lambda row: make_key(*(row[field] for field in KEY_FIELDS)), axis=1
    )

    merged = gold.merge(
        pred[["_key"] + SCORE_FIELDS],
        on="_key",
        how="left",
        suffixes=("_gold", "_pred"),
        validate="one_to_one",
        indicator=True,
    )

    missing = merged["_merge"].eq("left_only")
    if missing.any():
        raise ValueError(
            f"Iteration {iteration}: {int(missing.sum())} gold rows have no prediction"
        )
    merged = merged.drop(columns="_merge").fillna("")

    rows = []
    for field in SCORE_FIELDS:
        y_true = merged[f"{field}_gold"].map(lambda x: normalize_label(x, field))
        y_pred = merged[f"{field}_pred"].map(lambda x: normalize_label(x, field))
        labels = sorted(set(y_true) | set(y_pred))

        rows.append({
            "signature_id": iteration,
            "field": field,
            "accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": precision_recall_fscore_support(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )[2],
            "n": len(merged),
            "result_file": result_name,
            "gold_file": gold_name,
            "stage": "Before RAG",
        })

    return rows


def score_rag_run(signature_id, result_name, gold_name):
    """Score after-RAG environment and source predictions."""
    result_path = RAG_RESULTS_DIR / result_name
    gold_path = SPLITS_DIR / gold_name

    if not result_path.exists():
        print(f"Skipping after-RAG signature {signature_id}: missing result file")
        return []

    pred = pd.read_csv(result_path, dtype=str).fillna("")
    rag_fields = ["environment_or_facility_location", "source_context"]
    rows = []

    # Older combined format: gold and prediction columns are in one CSV.
    legacy_pairs = {
        "environment_or_facility_location": (
            "location_of_concern",
            "pred_location_of_concern",
        ),
        "source_context": ("source_context", "pred_source_context"),
    }
    if all(
        column in pred.columns
        for pair in legacy_pairs.values()
        for column in pair
    ):
        comparisons = {
            field: (pred[gold_col], pred[pred_col])
            for field, (gold_col, pred_col) in legacy_pairs.items()
        }

    # Newer combined format with pred_ prefixes.
    elif all(
        field in pred.columns and f"pred_{field}" in pred.columns
        for field in rag_fields
    ):
        comparisons = {
            field: (pred[field], pred[f"pred_{field}"])
            for field in rag_fields
        }

    # Newer prediction-only format: match it to the corresponding gold JSON.
    else:
        required = KEY_FIELDS + rag_fields
        missing_columns = [field for field in required if field not in pred.columns]
        if missing_columns:
            print(
                f"Skipping after-RAG signature {signature_id}: "
                f"missing columns {missing_columns}"
            )
            return []
        if not gold_path.exists():
            print(f"Skipping after-RAG signature {signature_id}: missing gold file")
            return []

        gold = load_gold(gold_path)
        pred["_key"] = pred.apply(
            lambda row: make_key(*(row[field] for field in KEY_FIELDS)), axis=1
        )
        merged = gold.merge(
            pred[["_key"] + rag_fields],
            on="_key",
            how="left",
            suffixes=("_gold", "_pred"),
            validate="one_to_one",
            indicator=True,
        )
        missing = merged["_merge"].eq("left_only")
        if missing.any():
            raise ValueError(
                f"After-RAG signature {signature_id}: "
                f"{int(missing.sum())} gold rows have no prediction"
            )
        merged = merged.drop(columns="_merge").fillna("")
        comparisons = {
            field: (merged[f"{field}_gold"], merged[f"{field}_pred"])
            for field in rag_fields
        }

    for field, (gold_values, predicted_values) in comparisons.items():
        y_true = gold_values.map(lambda x: normalize_label(x, field))
        y_pred = predicted_values.map(lambda x: normalize_label(x, field))
        labels = sorted(set(y_true) | set(y_pred))
        rows.append({
            "signature_id": signature_id,
            "field": field,
            "accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": precision_recall_fscore_support(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )[2],
            "n": len(y_true),
            "result_file": result_name,
            "gold_file": gold_name,
            "stage": "After RAG",
        })

    return rows


def save_graph(metrics, signature_order, figure_path, include_rag):
    """Save one graph, either with or without the after-RAG series."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)

    for axis, field in zip(axes.flat, SCORE_FIELDS):
        before = metrics[
            (metrics["field"] == field) & (metrics["stage"] == "Before RAG")
        ].sort_values("iteration")
        axis.plot(
            before["iteration"], before["accuracy"], "o-", label="Accuracy"
        )
        axis.plot(
            before["iteration"], before["macro_f1"], "s--", label="Macro F1"
        )

        if include_rag and field in {
            "environment_or_facility_location",
            "source_context",
        }:
            after = metrics[
                (metrics["field"] == field) & (metrics["stage"] == "After RAG")
            ].sort_values("iteration")
            axis.plot(
                after["iteration"],
                after["accuracy"],
                "^:",
                linewidth=2,
                label="Accuracy after RAG",
            )
            axis.plot(
                after["iteration"],
                after["macro_f1"],
                "D:",
                linewidth=2,
                label="Macro F1 after RAG",
            )

        axis.set_title(FIELD_TITLES[field])
        axis.set_ylim(0, 1.03)
        axis.grid(alpha=0.25)
        axis.set_xticks(range(1, len(signature_order) + 1))

    axes[0, 0].legend()
    if include_rag:
        axes[0, 2].legend(fontsize=8)
        axes[1, 0].legend(fontsize=8)

    fig.supxlabel("Signature iteration")
    fig.supylabel("Score")
    title = "Pass 2 performance across signature iterations"
    if include_rag:
        title += " with RAG refinement"
    fig.suptitle(title, fontsize=15)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    metric_rows = []
    for signature_id, (result_name, gold_name) in sorted(RUNS.items()):
        metric_rows.extend(score_run(signature_id, result_name, gold_name))

    for signature_id, result_name in sorted(RAG_RUNS.items()):
        if signature_id not in RUNS:
            print(f"Skipping unmatched after-RAG signature {signature_id}")
            continue
        gold_name = RUNS[signature_id][1]
        metric_rows.extend(score_rag_run(signature_id, result_name, gold_name))

    if not metric_rows:
        raise RuntimeError("No result/gold pairs could be evaluated. Check RUNS above.")

    metrics = pd.DataFrame(metric_rows)
    signature_order = sorted(RUNS)
    displayed_iteration = {
        signature_id: number
        for number, signature_id in enumerate(signature_order, start=1)
    }
    metrics["iteration"] = metrics["signature_id"].map(displayed_iteration)
    metrics = metrics.sort_values(["iteration", "stage", "field"])
    metrics_path = BASE_DIR / "Performance_results" / "signature_progress_metrics.csv"
    without_rag_path = (
        BASE_DIR / "Performance_results" / "signature_progress_without_rag.png"
    )
    with_rag_path = (
        BASE_DIR / "Performance_results" / "signature_progress_with_rag.png"
    )
    metrics.to_csv(metrics_path, index=False)

    save_graph(metrics, signature_order, without_rag_path, include_rag=False)
    save_graph(metrics, signature_order, with_rag_path, include_rag=True)

    print(f"Saved metrics: {metrics_path}")
    print(f"Saved graph without RAG: {without_rag_path}")
    print(f"Saved graph with RAG:    {with_rag_path}")


if __name__ == "__main__":
    main()
