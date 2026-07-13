import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
)


# =========================================================
# Configuration
# =========================================================

DATA_SPLIT = "dev"

# Print precision, recall, and F1 for each individual class.
PRINT_PER_CLASS_SCORES = True


# =========================================================
# Paths
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
REPO_DIR = BASE_DIR.parent.parent

GOLD_JSON = (
    BASE_DIR
    / "split_sets"
    / "2026_07_13_grouped_clean"
    / f"{DATA_SPLIT}.json"
)

# Pre-RAG Pass 2 predictions.
PREDICTIONS_CSV = (
    REPO_DIR
    / "outputs"
    / f"pass2_{DATA_SPLIT}"
    / "pass2_results_afterRAG.csv"    # pass2_results.csv   # pass2_results_afterRAG.csv
)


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
    """
    Normalize capitalization and whitespace.
    """

    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    return " ".join(
        str(value).strip().casefold().split()
    )


def normalize_chunk_id(value) -> str:
    """
    Normalize numeric and text chunk IDs.
    """

    value = normalize_text(value)

    try:
        return str(int(float(value)))
    except (ValueError, TypeError):
        return value


def normalize_label(value, field: str) -> str:
    """
    Normalize a gold or predicted label.

    For source_context, map the old detailed taxonomy into
    the new simplified taxonomy before calculating metrics.
    """

    value = normalize_text(value)

    # -----------------------------------------------------
    # Simplified source-context taxonomy
    # -----------------------------------------------------

    if field == "source_context":

        source_context_mapping = {
            # These categories were removed from the new taxonomy.
            "downstream of both tailings and waste rock":
                "downstream of unspecified mine influence",

            "downstream of pit lake":
                "downstream of unspecified mine influence",
        }

        value = source_context_mapping.get(
            value,
            value,
        )

    # -----------------------------------------------------
    # Binary seasonality evaluation
    # -----------------------------------------------------

    if field == "seasonality":

        if value in {
            "linked to freshet",
            "freshet",
            "freshet-related",
            "freshet related",
        }:
            return "linked_to_freshet"

        return "not_linked_to_freshet"

    # -----------------------------------------------------
    # Existing unknown/not-applicable grouping
    # -----------------------------------------------------

    if value in {
        "",
        "unknown",
        "unknown / needs rag",
        "not applicable",
    }:
        return "unknown_or_not_applicable"

    # -----------------------------------------------------
    # Year normalization
    # -----------------------------------------------------

    if field == "year_of_concern":

        if value == "several years (specify below)":
            return "several years"

        try:
            return str(int(float(value)))
        except (ValueError, TypeError):
            pass

    return value


def make_key(
    chunk_id,
    contaminant,
    concern_type,
) -> tuple[str, str, str]:
    """
    Create the matching key used for gold and predictions.
    """

    return (
        normalize_chunk_id(chunk_id),
        normalize_text(contaminant),
        normalize_text(concern_type),
    )


# =========================================================
# Read Label Studio annotations
# =========================================================

def get_annotation_fields(task: dict) -> dict:
    """
    Extract the scored fields from a Label Studio task.
    """

    annotations = [
        annotation
        for annotation in task.get("annotations", [])
        if not annotation.get("was_cancelled", False)
    ]

    if not annotations:
        raise ValueError(
            f"Task {task.get('id')} has no completed annotation."
        )

    # Use the latest completed annotation.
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
    """
    Load the gold Label Studio JSON into a DataFrame.
    """

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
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
            row[field] = labels.get(
                field,
                "",
            )

        row["_key"] = make_key(
            row["chunk_id"],
            row["contaminant"],
            row["concern_type"],
        )

        rows.append(row)

    return pd.DataFrame(rows)


# =========================================================
# Check input files
# =========================================================

if not GOLD_JSON.exists():
    raise FileNotFoundError(
        f"Gold JSON was not found:\n{GOLD_JSON.resolve()}"
    )

if not PREDICTIONS_CSV.exists():
    raise FileNotFoundError(
        "Predictions CSV was not found:\n"
        f"{PREDICTIONS_CSV.resolve()}"
    )


# =========================================================
# Load data
# =========================================================

gold = load_gold(
    GOLD_JSON
)

pred = pd.read_csv(
    PREDICTIONS_CSV,
    dtype=str,
).fillna("")


print("\n=== Files being evaluated ===\n")

print(
    f"Gold labels: {GOLD_JSON.resolve()}"
)

print(
    f"Predictions: {PREDICTIONS_CSV.resolve()}"
)


print("\n=== Number of rows ===\n")

print(
    f"Gold rows:       {len(gold)}"
)

print(
    f"Prediction rows: {len(pred)}"
)


# =========================================================
# Validate prediction columns
# =========================================================

required_prediction_columns = (
    KEY_FIELDS
    + SCORE_FIELDS
)

missing_columns = [
    column
    for column in required_prediction_columns
    if column not in pred.columns
]

if missing_columns:
    raise ValueError(
        "Prediction CSV is missing these columns:\n"
        + "\n".join(missing_columns)
    )


# =========================================================
# Create prediction keys
# =========================================================

pred["_key"] = pred.apply(
    lambda row: make_key(
        row["chunk_id"],
        row["contaminant"],
        row["concern_type"],
    ),
    axis=1,
)


# =========================================================
# Validate unique keys
# =========================================================

if gold["_key"].duplicated().any():

    duplicates = gold.loc[
        gold["_key"].duplicated(
            keep=False
        ),
        "_key",
    ].tolist()

    raise ValueError(
        "Duplicate matching keys were found in the gold JSON:\n"
        f"{duplicates[:10]}"
    )


if pred["_key"].duplicated().any():

    duplicates = pred.loc[
        pred["_key"].duplicated(
            keep=False
        ),
        "_key",
    ].tolist()

    raise ValueError(
        "Duplicate matching keys were found in predictions:\n"
        f"{duplicates[:10]}"
    )


# =========================================================
# Match gold labels and predictions
# =========================================================

merged = gold.merge(
    pred[
        ["_key"] + SCORE_FIELDS
    ],
    on="_key",
    how="left",
    suffixes=(
        "_gold",
        "_pred",
    ),
    validate="one_to_one",
    indicator=True,
)


missing_prediction_rows = (
    merged["_merge"] == "left_only"
)

if missing_prediction_rows.any():

    print(
        "\nGold tasks with no matching prediction:\n"
    )

    for key in merged.loc[
        missing_prediction_rows,
        "_key",
    ].tolist():
        print(
            f"  {key}"
        )

    raise ValueError(
        f"{int(missing_prediction_rows.sum())} gold tasks "
        "have no matching prediction."
    )


merged = (
    merged
    .drop(columns="_merge")
    .fillna("")
)


# =========================================================
# Calculate metrics
# =========================================================

metric_rows = []
class_metric_rows = []
field_match_columns = []


for field in SCORE_FIELDS:

    y_true = merged[
        f"{field}_gold"
    ].apply(
        lambda value: normalize_label(
            value,
            field,
        )
    )

    y_pred = merged[
        f"{field}_pred"
    ].apply(
        lambda value: normalize_label(
            value,
            field,
        )
    )

    # Make truly missing predictions visibly incorrect.
    y_pred = y_pred.replace(
        "",
        "__missing_prediction__",
    )

    labels = sorted(
        set(y_true.tolist())
        | set(y_pred.tolist())
    )

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    (
        macro_precision,
        macro_recall,
        macro_f1,
        _,
    ) = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )

    (
        weighted_precision,
        weighted_recall,
        weighted_f1,
        _,
    ) = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="weighted",
        zero_division=0,
    )

    matched = (
        y_true == y_pred
    )

    field_match_columns.append(
        matched.rename(field)
    )

    metric_rows.append({
        "field": field,
        "n_samples": len(y_true),
        "n_classes": y_true.nunique(),
        "n_correct": int(
            matched.sum()
        ),
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    })

    (
        class_precision,
        class_recall,
        class_f1,
        class_support,
    ) = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average=None,
        zero_division=0,
    )

    for (
        label,
        precision,
        recall,
        f1,
        support,
    ) in zip(
        labels,
        class_precision,
        class_recall,
        class_f1,
        class_support,
    ):

        class_metric_rows.append({
            "field": field,
            "label": label,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(support),
        })


metrics = pd.DataFrame(
    metric_rows
)

class_metrics = pd.DataFrame(
    class_metric_rows
)


# =========================================================
# Calculate all-fields exact-match accuracy
# =========================================================

field_matches = pd.concat(
    field_match_columns,
    axis=1,
)

all_fields_correct = (
    field_matches.all(axis=1)
)

all_fields_exact_match = (
    all_fields_correct.mean()
)

number_all_fields_correct = int(
    all_fields_correct.sum()
)


# =========================================================
# Print primary scores
# =========================================================

print(
    "\n=== Pass 2 performance by field "
    "(simplified source taxonomy) ===\n"
)

print(
    metrics[
        [
            "field",
            "n_samples",
            "n_classes",
            "n_correct",
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "weighted_f1",
        ]
    ].to_string(
        index=False,
        float_format=(
            lambda value: f"{value:.3f}"
        ),
    )
)


print(
    "\n=== Complete-record performance "
    "(simplified source taxonomy) ===\n"
)

print(
    "Rows with every field correct: "
    f"{number_all_fields_correct}/{len(merged)}"
)

print(
    "All-fields exact-match accuracy: "
    f"{all_fields_exact_match:.3f}"
)


# =========================================================
# Print per-class scores
# =========================================================

if PRINT_PER_CLASS_SCORES:

    print(
        "\n=== Per-class performance "
        "(simplified source taxonomy) ===\n"
    )

    for field in SCORE_FIELDS:

        print(
            f"\n--- {field} ---\n"
        )

        field_scores = class_metrics[
            class_metrics["field"] == field
        ][
            [
                "label",
                "precision",
                "recall",
                "f1",
                "support",
            ]
        ]

        print(
            field_scores.to_string(
                index=False,
                float_format=(
                    lambda value: f"{value:.3f}"
                ),
            )
        )


# =========================================================
# Broad source-context evaluation
# =========================================================

def normalize_broad_source_context(value) -> str:
    """
    Merge all downstream source-context labels into one
    broad downstream class.

    This accepts both the old and simplified taxonomies.
    """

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

    if value == (
        "upstream of mine influence / reference site"
    ):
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


# Create broad gold and prediction labels.
broad_source_gold = merged[
    "source_context_gold"
].apply(
    normalize_broad_source_context
)

broad_source_pred = merged[
    "source_context_pred"
].apply(
    normalize_broad_source_context
)


broad_labels = sorted(
    set(broad_source_gold)
    | set(broad_source_pred)
)


# =========================================================
# Broad overall metrics
# =========================================================

broad_accuracy = accuracy_score(
    broad_source_gold,
    broad_source_pred,
)

(
    broad_macro_precision,
    broad_macro_recall,
    broad_macro_f1,
    _,
) = precision_recall_fscore_support(
    broad_source_gold,
    broad_source_pred,
    labels=broad_labels,
    average="macro",
    zero_division=0,
)

(
    broad_weighted_precision,
    broad_weighted_recall,
    broad_weighted_f1,
    _,
) = precision_recall_fscore_support(
    broad_source_gold,
    broad_source_pred,
    labels=broad_labels,
    average="weighted",
    zero_division=0,
)


print(
    "\n=== Broad source-context performance ===\n"
)

print(
    f"Accuracy:          {broad_accuracy:.3f}"
)

print(
    f"Macro precision:   {broad_macro_precision:.3f}"
)

print(
    f"Macro recall:      {broad_macro_recall:.3f}"
)

print(
    f"Macro F1:          {broad_macro_f1:.3f}"
)

print(
    f"Weighted F1:       {broad_weighted_f1:.3f}"
)


# =========================================================
# Broad per-class scores
# =========================================================

(
    broad_class_precision,
    broad_class_recall,
    broad_class_f1,
    broad_class_support,
) = precision_recall_fscore_support(
    broad_source_gold,
    broad_source_pred,
    labels=broad_labels,
    average=None,
    zero_division=0,
)


broad_class_metrics = pd.DataFrame({
    "label": broad_labels,
    "precision": broad_class_precision,
    "recall": broad_class_recall,
    "f1": broad_class_f1,
    "support": broad_class_support.astype(int),
})


print(
    "\n=== Broad source-context "
    "per-class performance ===\n"
)

print(
    broad_class_metrics.to_string(
        index=False,
        float_format=(
            lambda value: f"{value:.3f}"
        ),
    )
)


# =========================================================
# Complete-record accuracy with broad source context
# =========================================================

broad_field_matches = (
    field_matches.copy()
)

broad_field_matches[
    "source_context"
] = (
    broad_source_gold
    == broad_source_pred
)

broad_all_fields_correct = (
    broad_field_matches.all(axis=1)
)

broad_exact_match = (
    broad_all_fields_correct.mean()
)

broad_number_correct = int(
    broad_all_fields_correct.sum()
)


print(
    "\n=== Complete-record performance "
    "with broad source context ===\n"
)

print(
    "Rows with every field correct: "
    f"{broad_number_correct}/{len(merged)}"
)

print(
    "All-fields exact-match accuracy: "
    f"{broad_exact_match:.3f}"
)