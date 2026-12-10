import os
import sys

sys.path.append(os.getcwd())

import json
import re

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
)

from Helper_functions.Small_helper_functions import loads_array_robust


# =========================================================
# Fields
# =========================================================

SCORE_FIELDS = [
    "measurement_type",
    "sample_medium",
    "environment_or_facility_location",
    "source_context",
    "seasonality",
    "year_of_concern",
]

CORE_FIELDS = [
    "measurement_type",
    "sample_medium",
    "seasonality",
    "year_of_concern",
]

RAG_FIELDS = [
    "environment_or_facility_location",
    "source_context",
]

OUTPUT_FIELDS = [
    "measurement_type",
    "sample_medium",
    "environment_or_facility_location",
    "source_context",
    "seasonality",
    "other_seasonality",
    "seepage_concentration",
    "other_concentration",
    "concern_location_name",
    "rag_query_location",
    "year_of_concern",
    "month_of_concern",
    "date_details",
    "confidence",
    "context",
]


# =========================================================
# Label normalization
# =========================================================

UNKNOWN_GROUP = {
    "",
    "unknown",
    "unknown / needs rag",
    "not applicable",
}

FRESHET_LABELS = {
    "linked to freshet",
    "linked_to_freshet",
    "freshet",
    "freshet-related",
    "freshet related",
}

YEAR_RANGE_PATTERN = re.compile(
    r"\b((?:19|20)\d{2})\s*(?:-|–|—|to)\s*((?:19|20)\d{2})\b",
    flags=re.IGNORECASE,
)


def normalize_text(value):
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


def extract_year_range(value):
    """
    Extract a year range such as:
        2000-2021
        2000–2021
        2000 to 2021

    Returns:
        (start_year, end_year), or None
    """

    value = normalize_text(value)
    match = YEAR_RANGE_PATTERN.search(value)

    if not match:
        return None

    return (
        int(match.group(1)),
        int(match.group(2)),
    )


def normalize_label(value, field):
    """
    Normalize gold and predicted labels before scoring.
    """

    value = normalize_text(value)

    # -----------------------------------------------------
    # Seasonality is scored as:
    # linked to freshet vs not linked to freshet
    # -----------------------------------------------------
    if field == "seasonality":
        if value in FRESHET_LABELS:
            return "linked_to_freshet"

        return "not_linked_to_freshet"

    # -----------------------------------------------------
    # Year
    # -----------------------------------------------------
    if field == "year_of_concern":
        # If the model incorrectly places a range in
        # year_of_concern, count the category as several years.
        if extract_year_range(value) is not None:
            return "several years"

        if value == "several years (specify below)":
            return "several years"

        if value in UNKNOWN_GROUP:
            return "unknown_or_not_applicable"

        try:
            year = int(float(value))

            if 1950 <= year <= 2026:
                return str(year)

        except (TypeError, ValueError):
            pass

        # Leave invalid values unchanged so they are counted
        # as incorrect rather than silently converted.
        return value

    # -----------------------------------------------------
    # Other categorical fields
    # -----------------------------------------------------
    if value in UNKNOWN_GROUP:
        return "unknown_or_not_applicable"

    return value


# =========================================================
# Load Label Studio tasks
# =========================================================

def load_tasks(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_annotation_fields(task):
    """
    Extract fields from the latest valid Label Studio annotation.
    """

    annotations = [
        annotation
        for annotation in task.get("annotations", [])
        if not annotation.get("was_cancelled", False)
    ]

    if not annotations:
        raise ValueError(
            f"Task {task.get('id')} has no valid annotation."
        )

    annotation = annotations[-1]
    fields = {}

    for result in annotation.get("result", []):
        field_name = result.get("from_name")
        value = result.get("value", {})

        if field_name not in OUTPUT_FIELDS:
            continue

        choices = value.get("choices", [])
        text = value.get("text", [])

        if choices:
            fields[field_name] = choices[0]

        elif text:
            fields[field_name] = text[0].strip()

    return fields


def task_to_gold(task):
    """
    Convert one Label Studio task into one flat gold row.
    """

    data = task.get("data", {})
    fields = get_annotation_fields(task)

    row = {
        "task_id": task.get("id"),
        "chunk_id": data.get("chunk_id"),
        "pdf_name": data.get("pdf_name", ""),
        "year_pdf": data.get(
            "year_pdf",
            data.get("year_chunk", ""),
        ),
        "text": data.get("text", ""),
        "contaminant": data.get("contaminant", ""),
        "concern_type": data.get("concern_type", ""),
    }

    for field in OUTPUT_FIELDS:
        row[f"gold_{field}"] = fields.get(
            field,
            "",
        )

    return row


def tasks_to_gold(tasks):
    """
    Convert all Label Studio tasks to a DataFrame.
    """

    return pd.DataFrame([
        task_to_gold(task)
        for task in tasks
    ])


# =========================================================
# Prediction parsing
# =========================================================

def parse_prediction(raw_mentions_json):
    """
    Parse mentions_json and return exactly one prediction object.
    """

    parsed = loads_array_robust(
        raw_mentions_json,
        default=[],
    )

    if isinstance(parsed, dict):
        return parsed

    if (
        isinstance(parsed, list)
        and len(parsed) > 0
        and isinstance(parsed[0], dict)
    ):
        return parsed[0]

    return {}


def parse_year(value):
    """
    Convert report year to an integer for the DSPy input.
    """

    try:
        return int(float(value))

    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Invalid report year: {value!r}"
        ) from error


# =========================================================
# Run predictor
# =========================================================

def run_model_on_set(gold_df, predictor):
    """
    Run one predictor on every Pass 2 task.
    """

    rows = []

    for index, row in gold_df.iterrows():
        print(
            f"  Row {index + 1}/{len(gold_df)}: "
            f"{row['chunk_id']} | "
            f"{row['contaminant']} | "
            f"{row['concern_type']}"
        )

        prediction_row = {
            "raw_mentions_json": "",
            "parse_error": "",
        }

        try:
            result = predictor(
                text=row["text"],
                year_chunk=parse_year(
                    row["year_pdf"]
                ),
                contaminant=row["contaminant"],
                concern_type=row["concern_type"],
            )

            raw_mentions_json = result.mentions_json

            prediction_row["raw_mentions_json"] = str(
                raw_mentions_json
            )

            prediction = parse_prediction(
                raw_mentions_json
            )

            for field in OUTPUT_FIELDS:
                prediction_row[f"pred_{field}"] = (
                    prediction.get(field, "")
                )

        except Exception as error:
            prediction_row["parse_error"] = str(error)

            for field in OUTPUT_FIELDS:
                prediction_row[f"pred_{field}"] = ""

            # A parse failure must not accidentally match a gold
            # unknown/not-applicable label.
            for field in SCORE_FIELDS:
                prediction_row[f"pred_{field}"] = (
                    "__parse_error__"
                )

        rows.append(prediction_row)

    return pd.DataFrame(rows)


# =========================================================
# Detailed comparison table
# =========================================================

def add_match_columns(df):
    """
    Add normalized gold, normalized prediction, and match columns.
    """

    df = df.copy()

    for field in SCORE_FIELDS:
        gold_column = f"gold_{field}"
        pred_column = f"pred_{field}"

        df[f"{field}_gold_normalized"] = (
            df[gold_column].apply(
                lambda value: normalize_label(
                    value,
                    field,
                )
            )
        )

        df[f"{field}_pred_normalized"] = (
            df[pred_column].apply(
                lambda value: normalize_label(
                    value,
                    field,
                )
            )
        )

        df[f"{field}_match"] = (
            df[f"{field}_gold_normalized"]
            == df[f"{field}_pred_normalized"]
        )

    return df


def make_final_df(tasks, predictor):
    """
    Build the main Pass 2 evaluation DataFrame.
    """

    gold_df = tasks_to_gold(tasks)

    pred_df = run_model_on_set(
        gold_df,
        predictor,
    )

    df = pd.concat(
        [
            gold_df.reset_index(drop=True),
            pred_df.reset_index(drop=True),
        ],
        axis=1,
    )

    return add_match_columns(df)


def expand_pred_mentions(df):
    """
    Produce a prediction-focused output similar to the Pass 1 df_pred.
    """

    output = df[
        [
            "task_id",
            "chunk_id",
            "pdf_name",
            "year_pdf",
            "contaminant",
            "concern_type",
            "text",
            "raw_mentions_json",
            "parse_error",
        ]
    ].copy()

    for field in OUTPUT_FIELDS:
        output[field] = df[f"pred_{field}"]

    return output


# =========================================================
# Metrics
# =========================================================

def compute_metrics(df):
    """
    Calculate field-level, exact-match, per-class, and year-range
    metrics for Pass 2.
    """

    field_metrics = {}
    per_class_rows = []

    # -----------------------------------------------------
    # Metrics for each scored field
    # -----------------------------------------------------
    for field in SCORE_FIELDS:
        y_true = df[
            f"{field}_gold_normalized"
        ]

        y_pred = df[
            f"{field}_pred_normalized"
        ]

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

        field_metrics[field] = {
            "n_samples": len(y_true),
            "n_classes": y_true.nunique(),
            "n_correct": int(
                (y_true == y_pred).sum()
            ),
            "accuracy": accuracy,
            "macro_precision": macro_precision,
            "macro_recall": macro_recall,
            "macro_f1": macro_f1,
            "weighted_precision": weighted_precision,
            "weighted_recall": weighted_recall,
            "weighted_f1": weighted_f1,
        }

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
            per_class_rows.append({
                "field": field,
                "label": label,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": int(support),
            })

    # -----------------------------------------------------
    # Exact-match performance
    # -----------------------------------------------------
    core_exact_match = df[
        [
            f"{field}_match"
            for field in CORE_FIELDS
        ]
    ].all(axis=1).mean()

    rag_fields_exact_match = df[
        [
            f"{field}_match"
            for field in RAG_FIELDS
        ]
    ].all(axis=1).mean()

    all_fields_exact_match = df[
        [
            f"{field}_match"
            for field in SCORE_FIELDS
        ]
    ].all(axis=1).mean()

    rows_all_fields_correct = int(
        df[
            [
                f"{field}_match"
                for field in SCORE_FIELDS
            ]
        ].all(axis=1).sum()
    )

    # -----------------------------------------------------
    # Average performance across field groups
    # -----------------------------------------------------
    core_mean_accuracy = np.mean([
        field_metrics[field]["accuracy"]
        for field in CORE_FIELDS
    ])

    core_mean_macro_f1 = np.mean([
        field_metrics[field]["macro_f1"]
        for field in CORE_FIELDS
    ])

    rag_mean_accuracy = np.mean([
        field_metrics[field]["accuracy"]
        for field in RAG_FIELDS
    ])

    rag_mean_macro_f1 = np.mean([
        field_metrics[field]["macro_f1"]
        for field in RAG_FIELDS
    ])

    # -----------------------------------------------------
    # Explicit year-range evaluation
    # -----------------------------------------------------
    gold_range_text = (
        df["gold_year_of_concern"].astype(str)
        + " "
        + df["gold_date_details"].astype(str)
    )

    pred_range_text = (
        df["pred_year_of_concern"].astype(str)
        + " "
        + df["pred_date_details"].astype(str)
    )

    gold_ranges = gold_range_text.apply(
        extract_year_range
    )

    pred_ranges = pred_range_text.apply(
        extract_year_range
    )

    gold_range_mask = gold_ranges.apply(
        lambda value: value is not None
    )

    n_gold_ranges = int(
        gold_range_mask.sum()
    )

    if n_gold_ranges > 0:
        range_results = [
            {
                "exact": gold_range == pred_range,
                "start": (
                    pred_range is not None
                    and gold_range[0] == pred_range[0]
                ),
                "end": (
                    pred_range is not None
                    and gold_range[1] == pred_range[1]
                ),
                "present": pred_range is not None,
            }
            for gold_range, pred_range, include
            in zip(
                gold_ranges,
                pred_ranges,
                gold_range_mask,
            )
            if include
        ]

        n_predicted_ranges = int(sum(
            result["present"]
            for result in range_results
        ))

        n_exact_ranges = int(sum(
            result["exact"]
            for result in range_results
        ))

        range_presence_rate = (
            n_predicted_ranges / n_gold_ranges
        )

        range_exact_match = (
            n_exact_ranges / n_gold_ranges
        )

        range_start_accuracy = (
            sum(
                result["start"]
                for result in range_results
            )
            / n_gold_ranges
        )

        range_end_accuracy = (
            sum(
                result["end"]
                for result in range_results
            )
            / n_gold_ranges
        )

    else:
        n_predicted_ranges = 0
        n_exact_ranges = 0
        range_presence_rate = np.nan
        range_exact_match = np.nan
        range_start_accuracy = np.nan
        range_end_accuracy = np.nan

    # -----------------------------------------------------
    # Parse success
    # -----------------------------------------------------
    parse_success_rate = (
        df["parse_error"]
        .astype(str)
        .str.strip()
        .eq("")
        .mean()
    )

    return {
        "fields": field_metrics,

        "summary": {
            "n_samples": len(df),
            "parse_success_rate": parse_success_rate,

            "core_mean_accuracy": core_mean_accuracy,
            "core_mean_macro_f1": core_mean_macro_f1,

            "rag_mean_accuracy": rag_mean_accuracy,
            "rag_mean_macro_f1": rag_mean_macro_f1,

            "core_exact_match": core_exact_match,
            "rag_fields_exact_match": rag_fields_exact_match,

            "rows_all_fields_correct": rows_all_fields_correct,
            "all_fields_exact_match": all_fields_exact_match,
        },

        "year_range": {
            "n_gold_ranges": n_gold_ranges,
            "n_predicted_ranges": n_predicted_ranges,
            "n_exact_ranges": n_exact_ranges,

            "range_presence_rate": range_presence_rate,
            "range_exact_match": range_exact_match,
            "range_start_accuracy": range_start_accuracy,
            "range_end_accuracy": range_end_accuracy,
        },

        "per_class_rows": per_class_rows,
    }