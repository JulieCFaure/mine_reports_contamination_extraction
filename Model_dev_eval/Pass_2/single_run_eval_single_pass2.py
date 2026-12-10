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

# Use "test" for direct comparison with the Overleaf table (n=68).
DATA_SPLIT = "dev"

PRINT_PER_CLASS_SCORES = True


# =========================================================
# Paths
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
REPO_DIR = BASE_DIR.parent.parent
MODEL_EVAL_DIR = REPO_DIR / "Model_dev_eval" / "Pass_2" / "Performance_results"

GOLD_JSON = (
    BASE_DIR
    / "HVC_split_sets"
    / "2026_08_25"
    / f"{DATA_SPLIT}.json"
)


# PREDICTIONS_CSV = (
#     REPO_DIR
#     / "outputs"
#     / f"pass2_{DATA_SPLIT}"
#     / "pass2_results_afterRAG.csv"    # use pass2_results_afterRAG.csv for post-RAG  pass2_results.csv
# )

PREDICTIONS_CSV = (
    MODEL_EVAL_DIR
    / "dev_runs_RAG_ replcing_both"
    / "2026_10_05_pass2_results_afterRAG_replace_both_k100.csv"    # use pass2_results_afterRAG.csv for post-RAG  pass2_results.csv
)

# =========================================================
# Fields
# =========================================================

KEY_FIELDS = [
    "chunk_id",
    "contaminant",
    "concern_type",
]

# Keep exactly the six fields used in the existing Overleaf table.
PAPER_SCORE_FIELDS = [
    "measurement_type",
    "sample_medium",
    "environment_or_facility_location",
    "source_context",
    "seasonality",
    "year_of_concern",
]

# These are the two fields whose taxonomy was restructured.
CURRENT_TAXONOMY_FIELDS = [
    "environment_or_facility_location",
    "source_context",
]


# =========================================================
# Current allowed classes from pass2_signature19
# =========================================================

CURRENT_ALLOWED_CLASSES = {
    "environment_or_facility_location": {
        "creek or river or lake",
        "groundwater / monitoring well",
        "seepage",
        "tailings facility",
        "waste rock / waste dumps",
        "pit",
        "permitted discharge site",
        "broad mine site / plant site",
        "unknown / needs rag",
        "not applicable",
    },

    "source_context": {
        "downstream of tailings",
        "downstream of waste rock",
        "downstream of both tailings and waste rock",
        "downstream of unspecified mine influence",
        "upstream of mine influence / reference site",
        "near mine influence",
        "away from mine influence",
        "unknown / needs rag",
        "not applicable",
    },
}


# =========================================================
# Basic normalization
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
# PAPER-COMPARABLE normalization
# =========================================================

def normalize_paper_label(value, field: str) -> str:
    """
    Normalize labels exactly in the spirit of the evaluator used
    for the existing Overleaf table.

    This section is deliberately conservative:
    - same six scored fields
    - seasonality remains binary freshet / not-freshet
    - unknown and not applicable remain grouped
    - legacy source-context categories are mapped into the same
      simplified source taxonomy used by the old evaluation

    Use these results for comparison with the existing table.
    """

    value = normalize_text(value)

    # -----------------------------------------------------
    # Source context: reproduce the old simplified scoring
    # -----------------------------------------------------

    if field == "source_context":

        source_context_mapping = {
            # Old category no longer in the new signature.
            "downstream of pit lake":
                "downstream of unspecified mine influence",

            # IMPORTANT:
            # Keep this mapping here ONLY for the paper-comparable
            # score because the previous evaluator collapsed it.
            "downstream of both tailings and waste rock":
                "downstream of unspecified mine influence",
        }

        value = source_context_mapping.get(
            value,
            value,
        )

    # -----------------------------------------------------
    # Binary seasonality evaluation used previously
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


# =========================================================
# CURRENT-TAXONOMY normalization
# =========================================================

def normalize_current_label(value) -> str:
    """
    For the current taxonomy, only normalize capitalization and
    whitespace. Do NOT collapse legitimate new classes.
    """

    return normalize_text(value)


# =========================================================
# Read Label Studio annotations
# =========================================================

def get_annotation_fields(task: dict) -> dict:
    """
    Extract the six fields used for performance evaluation.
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

    annotation = annotations[-1]

    fields = {}

    for result in annotation.get("result", []):

        field_name = result.get("from_name")

        if field_name not in PAPER_SCORE_FIELDS:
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

        for field in PAPER_SCORE_FIELDS:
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
# Generic metric function
# =========================================================

def evaluate_fields(
    merged: pd.DataFrame,
    fields: list[str],
    normalizer,
):
    """
    Calculate accuracy, macro metrics, weighted F1, per-class
    metrics, and complete-record exact match.
    """

    metric_rows = []
    class_metric_rows = []
    field_match_columns = []

    for field in fields:

        y_true = merged[
            f"{field}_gold"
        ].apply(
            lambda value: normalizer(
                value,
                field,
            )
            if normalizer is normalize_paper_label
            else normalizer(value)
        )

        y_pred = merged[
            f"{field}_pred"
        ].apply(
            lambda value: normalizer(
                value,
                field,
            )
            if normalizer is normalize_paper_label
            else normalizer(value)
        )

        # A truly absent prediction should never accidentally match.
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
            "n_classes_gold": y_true.nunique(),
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

    field_matches = pd.concat(
        field_match_columns,
        axis=1,
    )

    all_fields_correct = (
        field_matches.all(axis=1)
    )

    exact_match = (
        all_fields_correct.mean()
    )

    number_exact = int(
        all_fields_correct.sum()
    )

    return (
        metrics,
        class_metrics,
        field_matches,
        exact_match,
        number_exact,
    )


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
    + PAPER_SCORE_FIELDS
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
        ["_key"] + PAPER_SCORE_FIELDS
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
# 1. PAPER-COMPARABLE PERFORMANCE
# =========================================================

(
    paper_metrics,
    paper_class_metrics,
    paper_field_matches,
    paper_exact_match,
    paper_number_exact,
) = evaluate_fields(
    merged=merged,
    fields=PAPER_SCORE_FIELDS,
    normalizer=normalize_paper_label,
)


print(
    "\n"
    "============================================================\n"
    "PRIMARY RESULT: PAPER-COMPARABLE PASS 2 PERFORMANCE\n"
    "============================================================\n"
)

print(
    "Use this section for comparison with the existing Overleaf "
    "Pre-RAG/Post-RAG table.\n"
)

print(
    paper_metrics[
        [
            "field",
            "n_samples",
            "n_classes_gold",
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
    "\nRows with every paper field correct: "
    f"{paper_number_exact}/{len(merged)}"
)

print(
    "All-fields exact-match accuracy: "
    f"{paper_exact_match:.3f}"
)


if PRINT_PER_CLASS_SCORES:

    print(
        "\n=== Paper-comparable per-class performance ===\n"
    )

    for field in PAPER_SCORE_FIELDS:

        print(
            f"\n--- {field} ---\n"
        )

        field_scores = paper_class_metrics[
            paper_class_metrics["field"] == field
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
# 2. VALIDATE CURRENT LOCATION/SOURCE TAXONOMIES
# =========================================================

print(
    "\n"
    "============================================================\n"
    "CURRENT-TAXONOMY VALIDATION\n"
    "============================================================\n"
)


taxonomy_is_valid = True


for field in CURRENT_TAXONOMY_FIELDS:

    allowed_values = (
        CURRENT_ALLOWED_CLASSES[field]
    )

    for dataset_name, suffix in [
        ("gold", "_gold"),
        ("predictions", "_pred"),
    ]:

        values = {
            normalize_text(value)
            for value in merged[
                f"{field}{suffix}"
            ]
        }

        invalid_values = sorted(
            value
            for value in values
            if value not in allowed_values
        )

        if invalid_values:

            taxonomy_is_valid = False

            print(
                f"INVALID {field} labels in {dataset_name}:"
            )

            for value in invalid_values:
                display_value = (
                    "<blank>"
                    if value == ""
                    else value
                )
                print(
                    f"  - {display_value}"
                )

            print()


if taxonomy_is_valid:

    print(
        "All gold and predicted location/source labels conform "
        "to the current pass2_signature19 taxonomy."
    )

else:

    print(
        "Current-taxonomy metrics are NOT reported because at "
        "least one obsolete, blank, or otherwise invalid "
        "location/source label is present."
    )

    print(
        "If the invalid values are in predictions, first confirm "
        "that pass2_results.csv was regenerated with the current "
        "signature."
    )


# =========================================================
# 3. STRICT CURRENT-TAXONOMY PERFORMANCE
# =========================================================

if taxonomy_is_valid:

    (
        current_metrics,
        current_class_metrics,
        current_field_matches,
        current_exact_match,
        current_number_exact,
    ) = evaluate_fields(
        merged=merged,
        fields=CURRENT_TAXONOMY_FIELDS,
        normalizer=normalize_current_label,
    )


    print(
        "\n"
        "============================================================\n"
        "STRICT CURRENT-TAXONOMY LOCATION/SOURCE PERFORMANCE\n"
        "============================================================\n"
    )

    print(
        "Use this section to assess the NEW environment/source "
        "definitions themselves. Do not substitute these values "
        "directly into the old Overleaf table unless that table "
        "is also recomputed under the new taxonomy.\n"
    )

    print(
        current_metrics[
            [
                "field",
                "n_samples",
                "n_classes_gold",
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
        "\nRows with both current location and source correct: "
        f"{current_number_exact}/{len(merged)}"
    )

    print(
        "Location+source exact-match accuracy: "
        f"{current_exact_match:.3f}"
    )


    if PRINT_PER_CLASS_SCORES:

        print(
            "\n=== Strict current-taxonomy per-class performance ===\n"
        )

        for field in CURRENT_TAXONOMY_FIELDS:

            print(
                f"\n--- {field} ---\n"
            )

            field_scores = current_class_metrics[
                current_class_metrics["field"] == field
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


    # =====================================================
    # 4. Broad source-context diagnostic
    # =====================================================

    def normalize_broad_current_source(value) -> str:
        """
        Collapse all current downstream classes into one broad
        mine-influence class. Keep all other current classes distinct.

        This is diagnostic only: it shows whether errors mainly concern
        WHICH mine source is responsible.
        """

        value = normalize_text(value)

        downstream_labels = {
            "downstream of tailings",
            "downstream of waste rock",
            "downstream of both tailings and waste rock",
            "downstream of unspecified mine influence",
        }

        if value in downstream_labels:
            return "downstream of mine influence"

        return value


    broad_gold = merged[
        "source_context_gold"
    ].apply(
        normalize_broad_current_source
    )

    broad_pred = merged[
        "source_context_pred"
    ].apply(
        normalize_broad_current_source
    )

    broad_labels = sorted(
        set(broad_gold.tolist())
        | set(broad_pred.tolist())
    )

    broad_accuracy = accuracy_score(
        broad_gold,
        broad_pred,
    )

    (
        broad_macro_precision,
        broad_macro_recall,
        broad_macro_f1,
        _,
    ) = precision_recall_fscore_support(
        broad_gold,
        broad_pred,
        labels=broad_labels,
        average="macro",
        zero_division=0,
    )


    print(
        "\n=== Broad current source-context diagnostic ===\n"
    )

    print(
        "All downstream classes are merged ONLY in this diagnostic."
    )

    print(
        f"Accuracy:        {broad_accuracy:.3f}"
    )

    print(
        f"Macro precision: {broad_macro_precision:.3f}"
    )

    print(
        f"Macro recall:    {broad_macro_recall:.3f}"
    )

    print(
        f"Macro F1:        {broad_macro_f1:.3f}"
    )


def normalize_binary_source(value) -> str:

    value = normalize_text(value)

    downstream_labels = {
        "downstream of tailings",
        "downstream of waste rock",
        "downstream of both tailings and waste rock",
        "downstream of unspecified mine influence",
    }

    if value in downstream_labels:
        return "downstream of mine"

    return "not downstream of mine"


binary_gold = merged[
    "source_context_gold"
].apply(
    normalize_binary_source
)

binary_pred = merged[
    "source_context_pred"
].apply(
    normalize_binary_source
)


binary_accuracy = accuracy_score(
    binary_gold,
    binary_pred,
)

(
    _,
    _,
    binary_macro_f1,
    _,
) = precision_recall_fscore_support(
    binary_gold,
    binary_pred,
    labels=[
        "downstream of mine",
        "not downstream of mine",
    ],
    average="macro",
    zero_division=0,
)


print(
    "\n"
    "============================================================\n"
    "BINARY SOURCE-CONTEXT DIAGNOSTIC\n"
    "============================================================\n"
)

print(
    "Downstream of mine vs. not downstream of mine"
)

print(
    f"Accuracy: {binary_accuracy:.3f}"
)

print(
    f"Macro F1: {binary_macro_f1:.3f}"
)

# =========================================================
# Notes
# =========================================================

print(
    "\n"
    "============================================================\n"
    "INTERPRETATION NOTES\n"
    "============================================================\n"
)

print(
    "- Primary paper-comparable scores use the same six fields as "
    "the existing table."
)

print(
    "- month_of_concern is intentionally NOT scored yet because "
    "the current gold set is not sufficiently populated for a "
    "meaningful comparison."
)

print(
    "- Free-text fields (concentrations, location names, context, "
    "date details, RAG query) require separate field-specific "
    "evaluation and are not included here."
)

print(
    "- Strict current-taxonomy metrics keep 'unknown / needs RAG' "
    "and 'not applicable' distinct and keep 'downstream of both "
    "tailings and waste rock' as its own source class."
)

print(
    "- If the gold labels themselves changed during restructuring, "
    "recompute the old model on the updated gold set before claiming "
    "a pure model-improvement comparison for location/source."
)