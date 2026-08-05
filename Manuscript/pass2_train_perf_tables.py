# pass2_train_perf_tables.py
# One simple CSV table for Signature 17 and RAG options.
# Uses the same matching logic as the working evaluation script:
# key = chunk_id + contaminant + concern_type

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


# =========================================================
# Paths
# =========================================================

ROOT = Path("/home/EAWAG/faurejul/GWF_NLP_Code")

GOLD_JSON = (
    ROOT
    / "Model_dev_eval"
    / "Pass_2"
    / "split_sets"
    / "2026_07_13_grouped_clean"
    / "train.json"
)

OUTDIR = ROOT / "Manuscript" / "Tables"
OUTDIR.mkdir(parents=True, exist_ok=True)

OUT_CSV = OUTDIR / "pass2_training_summary_sig17_rag.csv"


# =========================================================
# Runs to evaluate
# =========================================================

RUNS = [
    {
        "run": "Signature 17, no RAG",
        "use_rag": False,
        "predictions_csv": ROOT
        / "Model_dev_eval"
        / "Pass_2"
        / "Performance_results"
        / "train_iterative_runs"
        / "2026_07_13_pass2_results_signature17.csv",
    },
    {
        "run": "RAG signature 1",
        "use_rag": True,
        "predictions_csv": ROOT
        / "Model_dev_eval"
        / "Pass_2"
        / "Performance_results"
        / "train_iterative_RAG_runs"
        / "2026_07_03_pass2_RAG_results_signature1.csv",
    },
    {
        "run": "RAG signature 2",
        "use_rag": True,
        "predictions_csv": ROOT
        / "Model_dev_eval"
        / "Pass_2"
        / "Performance_results"
        / "train_iterative_RAG_runs"
        / "2026_07_03_pass2_RAG_results_signature2.csv",
    },
    {
        "run": "RAG signature 3",
        "use_rag": True,
        "predictions_csv": ROOT
        / "Model_dev_eval"
        / "Pass_2"
        / "Performance_results"
        / "train_iterative_RAG_runs"
        / "2026_07_03_pass2_RAG_results_signature3.csv",
    },
    {
        "run": "RAG signature 5",
        "use_rag": True,
        "predictions_csv": ROOT
        / "Model_dev_eval"
        / "Pass_2"
        / "Performance_results"
        / "train_iterative_RAG_runs"
        / "2026_07_10_pass2_RAG_results_signature5.csv",
    },
]


# =========================================================
# Fields
# =========================================================

KEY_FIELDS = [
    "chunk_id",
    "contaminant",
    "concern_type",
]

SCORE_FIELDS = [
    "measurement_type",
    "sample_medium",
    "environment_or_facility_location",
    "source_context",
    "seasonality",
    "year_of_concern",
]


# =========================================================
# Normalization
# =========================================================

def normalize_text(value) -> str:
    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    return " ".join(str(value).strip().casefold().split())


def normalize_chunk_id(value) -> str:
    value = normalize_text(value)

    try:
        return str(int(float(value)))
    except (ValueError, TypeError):
        return value


def normalize_label(value, field: str) -> str:
    value = normalize_text(value)

    if field == "source_context":
        source_context_mapping = {
            "downstream of both tailings and waste rock":
                "downstream of unspecified mine influence",
            "downstream of pit lake":
                "downstream of unspecified mine influence",
        }

        value = source_context_mapping.get(value, value)

    if field == "seasonality":
        if value in {
            "linked to freshet",
            "freshet",
            "freshet-related",
            "freshet related",
        }:
            return "linked_to_freshet"

        return "not_linked_to_freshet"

    if value in {
        "",
        "unknown",
        "unknown / needs rag",
        "not applicable",
    }:
        return "unknown_or_not_applicable"

    if field == "year_of_concern":
        if value == "several years (specify below)":
            return "several years"

        try:
            return str(int(float(value)))
        except (ValueError, TypeError):
            pass

    return value


def normalize_broad_source_context(value) -> str:
    value = normalize_text(value)

    downstream_labels = {
        "downstream of tailings",
        "downstream of pit lake",
        "downstream of waste rock",
        "downstream of both tailings and waste rock",
        "downstream of unspecified mine influence",
        "downstream of mine influence",
    }

    if value in downstream_labels:
        return "downstream of mine influence"

    if value == "upstream of mine influence / reference site":
        return "upstream / reference site"

    if value == "near mine influence":
        return "near mine influence"

    if value == "away from mine influence":
        return "away from mine influence"

    if value in {
        "",
        "unknown",
        "unknown / needs rag",
        "not applicable",
    }:
        return "unknown_or_not_applicable"

    return value


def make_key(chunk_id, contaminant, concern_type):
    return (
        normalize_chunk_id(chunk_id),
        normalize_text(contaminant),
        normalize_text(concern_type),
    )


# =========================================================
# Load gold labels
# =========================================================

def get_annotation_fields(task: dict) -> dict:
    annotations = [
        annotation
        for annotation in task.get("annotations", [])
        if not annotation.get("was_cancelled", False)
    ]

    if not annotations:
        raise ValueError(f"Task {task.get('id')} has no completed annotation.")

    annotation = annotations[-1]

    fields = {}

    for result in annotation.get("result", []):
        field_name = result.get("from_name")

        if field_name not in SCORE_FIELDS:
            continue

        value = result.get("value", {})
        choices = value.get("choices", [])
        text = value.get("text", [])

        if choices:
            fields[field_name] = choices[0]
        elif text:
            fields[field_name] = text[0]

    return fields


def load_gold(path: Path) -> pd.DataFrame:
    with path.open("r", encoding="utf-8") as file:
        tasks = json.load(file)

    rows = []

    for task in tasks:
        data = task.get("data", {})
        labels = get_annotation_fields(task)

        row = {
            "chunk_id": data.get("chunk_id"),
            "contaminant": data.get("contaminant"),
            "concern_type": data.get("concern_type"),
        }

        for field in SCORE_FIELDS:
            row[field] = labels.get(field, "")

        row["_key"] = make_key(
            row["chunk_id"],
            row["contaminant"],
            row["concern_type"],
        )

        rows.append(row)

    return pd.DataFrame(rows)


# =========================================================
# Prediction column handling
# =========================================================

def choose_prediction_column(pred: pd.DataFrame, field: str, use_rag: bool) -> str:
    candidates = []

    if use_rag and field == "environment_or_facility_location":
        candidates.extend([
            "environment_or_facility_location_afterRAG",
            "environment_afterRAG",
            "environment_or_facility_location_rag",
            "environment_rag",
            "updated_environment_or_facility_location",
            "updated_environment",
            "rag_environment_or_facility_location",
            "rag_environment",
        ])

    if use_rag and field == "source_context":
        candidates.extend([
            "source_context_afterRAG",
            "source_context_rag",
            "updated_source_context",
            "rag_source_context",
        ])

    candidates.extend([
        field,
        f"pred_{field}",
        f"prediction_{field}",
        f"predicted_{field}",
        f"{field}_pred",
        f"{field}_prediction",
    ])

    lower_map = {column.casefold(): column for column in pred.columns}

    for candidate in candidates:
        if candidate in pred.columns:
            return candidate

        if candidate.casefold() in lower_map:
            return lower_map[candidate.casefold()]

    raise ValueError(
        f"Could not find prediction column for field '{field}'. "
        f"Available columns:\n{list(pred.columns)}"
    )


def load_predictions(path: Path, use_rag: bool) -> pd.DataFrame:
    pred_raw = pd.read_csv(path, dtype=str).fillna("")

    required_key_columns = KEY_FIELDS

    missing_key_columns = [
        column for column in required_key_columns
        if column not in pred_raw.columns
    ]

    if missing_key_columns:
        raise ValueError(
            f"Prediction file is missing key columns: {missing_key_columns}\n"
            f"{path}"
        )

    pred = pred_raw[KEY_FIELDS].copy()

    for field in SCORE_FIELDS:
        selected_column = choose_prediction_column(
            pred_raw,
            field,
            use_rag=use_rag,
        )

        pred[field] = pred_raw[selected_column]

    pred["_key"] = pred.apply(
        lambda row: make_key(
            row["chunk_id"],
            row["contaminant"],
            row["concern_type"],
        ),
        axis=1,
    )

    return pred


# =========================================================
# Evaluation
# =========================================================

def safe_metrics(y_true, y_pred):
    labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))

    accuracy = accuracy_score(y_true, y_pred)

    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )

    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="weighted",
        zero_division=0,
    )

    return {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }


def evaluate_run(gold: pd.DataFrame, run: dict) -> dict:
    pred_path = run["predictions_csv"]
    use_rag = run["use_rag"]

    pred = load_predictions(pred_path, use_rag=use_rag)

    pred_duplicate_keys = int(pred["_key"].duplicated().sum())
    gold_duplicate_keys = int(gold["_key"].duplicated().sum())

    if gold_duplicate_keys > 0:
        raise ValueError("Duplicate keys found in gold labels.")

    if pred_duplicate_keys > 0:
        print(
            f"WARNING: {run['run']} has {pred_duplicate_keys} duplicate prediction keys. "
            "Keeping first occurrence."
        )
        pred = pred.drop_duplicates("_key", keep="first")

    merged = gold.merge(
        pred[["_key"] + SCORE_FIELDS],
        on="_key",
        how="left",
        suffixes=("_gold", "_pred"),
        indicator=True,
    )

    matched = merged[merged["_merge"] == "both"].copy()
    missing_predictions = int((merged["_merge"] == "left_only").sum())

    row = {
        "run": run["run"],
        "use_rag": use_rag,
        "prediction_file": str(pred_path),
        "n_gold": len(gold),
        "n_pred": len(pred),
        "n_matched": len(matched),
        "n_missing_predictions": missing_predictions,
        "matching_key": "chunk_id + contaminant + concern_type",
    }

    field_match_columns = []

    for field in SCORE_FIELDS:
        y_true = matched[f"{field}_gold"].apply(
            lambda value: normalize_label(value, field)
        )

        y_pred = matched[f"{field}_pred"].apply(
            lambda value: normalize_label(value, field)
        )

        y_pred = y_pred.replace("", "__missing_prediction__")

        scores = safe_metrics(y_true, y_pred)

        correct = y_true == y_pred
        field_match_columns.append(correct.rename(field))

        row[f"{field}_accuracy"] = scores["accuracy"]
        row[f"{field}_macro_precision"] = scores["macro_precision"]
        row[f"{field}_macro_recall"] = scores["macro_recall"]
        row[f"{field}_macro_f1"] = scores["macro_f1"]
        row[f"{field}_weighted_f1"] = scores["weighted_f1"]
        row[f"{field}_n_correct"] = int(correct.sum())
        row[f"{field}_n_classes"] = int(y_true.nunique())

    field_matches = pd.concat(field_match_columns, axis=1)

    row["all_fields_exact_match"] = field_matches.all(axis=1).mean()

    row["env_source_exact_match"] = (
        field_matches["environment_or_facility_location"]
        & field_matches["source_context"]
    ).mean()

    broad_source_gold = matched["source_context_gold"].apply(
        normalize_broad_source_context
    )

    broad_source_pred = matched["source_context_pred"].apply(
        normalize_broad_source_context
    )

    broad_scores = safe_metrics(
        broad_source_gold,
        broad_source_pred,
    )

    row["broad_source_context_accuracy"] = broad_scores["accuracy"]
    row["broad_source_context_macro_precision"] = broad_scores["macro_precision"]
    row["broad_source_context_macro_recall"] = broad_scores["macro_recall"]
    row["broad_source_context_macro_f1"] = broad_scores["macro_f1"]
    row["broad_source_context_weighted_f1"] = broad_scores["weighted_f1"]

    broad_field_matches = field_matches.copy()
    broad_field_matches["source_context"] = (
        broad_source_gold == broad_source_pred
    )

    row["all_fields_exact_match_broad_source"] = (
        broad_field_matches.all(axis=1).mean()
    )

    row["env_broad_source_exact_match"] = (
        broad_field_matches["environment_or_facility_location"]
        & broad_field_matches["source_context"]
    ).mean()

    return row


# =========================================================
# Main
# =========================================================

def main():
    if not GOLD_JSON.exists():
        raise FileNotFoundError(f"Gold JSON not found:\n{GOLD_JSON}")

    print(f"Gold labels: {GOLD_JSON}")
    gold = load_gold(GOLD_JSON)
    print(f"Gold rows: {len(gold)}")

    rows = []

    for run in RUNS:
        pred_path = run["predictions_csv"]

        if not pred_path.exists():
            print(f"SKIP missing: {pred_path}")
            continue

        print(f"Evaluating: {run['run']}")
        rows.append(evaluate_run(gold, run))

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)

    display_cols = [
        "run",
        "n_matched",
        "n_missing_predictions",
        "measurement_type_accuracy",
        "sample_medium_accuracy",
        "environment_or_facility_location_accuracy",
        "environment_or_facility_location_macro_f1",
        "source_context_accuracy",
        "source_context_macro_f1",
        "broad_source_context_accuracy",
        "broad_source_context_macro_f1",
        "year_of_concern_accuracy",
        "env_source_exact_match",
        "env_broad_source_exact_match",
        "all_fields_exact_match",
        "all_fields_exact_match_broad_source",
    ]

    display_cols = [col for col in display_cols if col in out.columns]

    print("\nSummary:")
    print(
        out[display_cols].to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

    print(f"\nSaved one CSV here:\n{OUT_CSV}")


if __name__ == "__main__":
    main()