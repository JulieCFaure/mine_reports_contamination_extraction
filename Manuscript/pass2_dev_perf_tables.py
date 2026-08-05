# pass2_dev_perf_tables.py
#
# Evaluate Signature 17 on the development set:
#   - no RAG
#   - RAG K=20
#   - RAG K=50
#   - RAG K=100
#
# Matching key:
#   chunk_id + contaminant + concern_type

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
)


# =========================================================
# Paths
# =========================================================

# This script is stored in:
# /home/EAWAG/faurejul/GWF_NLP_Code/Manuscript/

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent

PASS2_DIR = ROOT / "Model_dev_eval" / "Pass_2"
PERFORMANCE_DIR = PASS2_DIR / "Performance_results"

GOLD_JSON = (
    PASS2_DIR
    / "split_sets"
    / "2026_07_13_grouped_clean"
    / "dev.json"
)

OUTDIR = SCRIPT_DIR / "Tables"
OUTDIR.mkdir(parents=True, exist_ok=True)

OUT_CSV = (
    OUTDIR
    / "pass2_dev_summary_sig17_rag_k.csv"
)


# =========================================================
# Runs
# =========================================================

RUNS = [
    {
        "run": "Signature 17, no RAG",
        "use_rag": False,
        "predictions_csv": (
            PERFORMANCE_DIR
            / "dev_runs"
            / "2026_07_16_pass2_sign17.csv"
        ),
    },
    {
        "run": "Signature 17 + RAG9, K=20",
        "use_rag": True,
        "predictions_csv": (
            PERFORMANCE_DIR
            / "dev_runs_RAG"
            / "2026_07_16_pass2_sign17_RAG9_K20.csv"
        ),
    },
    {
        "run": "Signature 17 + RAG9, K=50",
        "use_rag": True,
        "predictions_csv": (
            PERFORMANCE_DIR
            / "dev_runs_RAG"
            / "2026_07_16_pass2_sign17_RAG9_K50.csv"
        ),
    },
    {
        "run": "Signature 17 + RAG9, K=100",
        "use_rag": True,
        "predictions_csv": (
            PERFORMANCE_DIR
            / "dev_runs_RAG"
            / "2026_07_16_pass2_sign17_RAG9_K100.csv"
        ),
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

SOURCE_CLASSES = {
    "tailings": "downstream of tailings",
    "waste_rock": "downstream of waste rock",
}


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

    return " ".join(
        str(value).strip().casefold().split()
    )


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

        value = source_context_mapping.get(
            value,
            value,
        )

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

    if value in {
        "downstream of tailings",
        "downstream of pit lake",
        "downstream of waste rock",
        "downstream of both tailings and waste rock",
        "downstream of unspecified mine influence",
        "downstream of mine influence",
    }:
        return "downstream of mine influence"

    if value == "upstream of mine influence / reference site":
        return "upstream / reference site"

    if value in {
        "near mine influence",
        "on mine site",
    }:
        return "on mine site"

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


def make_key(
    chunk_id,
    contaminant,
    concern_type,
):
    return (
        normalize_chunk_id(chunk_id),
        normalize_text(contaminant),
        normalize_text(concern_type),
    )


# =========================================================
# Gold labels
# =========================================================

def get_annotation_fields(task: dict) -> dict:
    annotations = [
        annotation
        for annotation in task.get("annotations", [])
        if not annotation.get("was_cancelled", False)
    ]

    if not annotations:
        raise ValueError(
            f"Task {task.get('id')} has no completed annotation."
        )

    fields = {}

    for result in annotations[-1].get("result", []):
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
# Prediction columns
# =========================================================

def choose_prediction_column(
    pred: pd.DataFrame,
    field: str,
    use_rag: bool,
) -> str:

    candidates = []

    if (
        use_rag
        and field == "environment_or_facility_location"
    ):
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

    # Fall back to the normal columns.
    candidates.extend([
        field,
        f"pred_{field}",
        f"prediction_{field}",
        f"predicted_{field}",
        f"{field}_pred",
        f"{field}_prediction",
    ])

    lower_map = {
        column.casefold(): column
        for column in pred.columns
    }

    for candidate in candidates:
        if candidate in pred.columns:
            return candidate

        if candidate.casefold() in lower_map:
            return lower_map[candidate.casefold()]

    raise ValueError(
        f"Could not find prediction column for '{field}'.\n"
        f"Available columns:\n{list(pred.columns)}"
    )


def load_predictions(
    path: Path,
    use_rag: bool,
) -> pd.DataFrame:

    pred_raw = pd.read_csv(
        path,
        dtype=str,
    ).fillna("")

    missing_keys = [
        field
        for field in KEY_FIELDS
        if field not in pred_raw.columns
    ]

    if missing_keys:
        raise ValueError(
            f"Prediction file is missing key columns: "
            f"{missing_keys}\n{path}"
        )

    pred = pred_raw[KEY_FIELDS].copy()

    for field in SCORE_FIELDS:
        selected_column = choose_prediction_column(
            pred_raw,
            field,
            use_rag=use_rag,
        )

        selected_values = pred_raw[selected_column].copy()

        # When a separate after-RAG column exists, blank values mean
        # that the original prediction was retained.
        if (
            use_rag
            and selected_column != field
            and field in pred_raw.columns
        ):
            selected_values = selected_values.where(
                selected_values.str.strip().ne(""),
                pred_raw[field],
            )

        pred[field] = selected_values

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
# Metrics
# =========================================================

def safe_metrics(
    y_true: pd.Series,
    y_pred: pd.Series,
) -> dict:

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
        _,
        _,
        weighted_f1,
        _,
    ) = precision_recall_fscore_support(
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


def add_source_class_metrics(
    row: dict,
    y_true: pd.Series,
    y_pred: pd.Series,
    short_name: str,
    label: str,
) -> None:

    true_positive = y_true == label
    predicted_positive = y_pred == label

    tp = int(
        (true_positive & predicted_positive).sum()
    )

    fp = int(
        (~true_positive & predicted_positive).sum()
    )

    fn = int(
        (true_positive & ~predicted_positive).sum()
    )

    true_n = tp + fn
    predicted_n = tp + fp

    precision = (
        tp / predicted_n
        if predicted_n > 0
        else 0.0
    )

    recall = (
        tp / true_n
        if true_n > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    prefix = f"source_{short_name}"

    row[f"{prefix}_precision"] = precision
    row[f"{prefix}_recall"] = recall
    row[f"{prefix}_f1"] = f1

    row[f"{prefix}_true_n"] = true_n
    row[f"{prefix}_predicted_n"] = predicted_n

    row[f"{prefix}_tp"] = tp
    row[f"{prefix}_fp"] = fp
    row[f"{prefix}_fn"] = fn


# =========================================================
# Evaluate one run
# =========================================================

def evaluate_run(
    gold: pd.DataFrame,
    run: dict,
) -> dict:

    pred_path = run["predictions_csv"]

    pred = load_predictions(
        pred_path,
        use_rag=run["use_rag"],
    )

    if gold["_key"].duplicated().any():
        raise ValueError(
            "Duplicate keys found in gold labels."
        )

    duplicate_predictions = int(
        pred["_key"].duplicated().sum()
    )

    if duplicate_predictions > 0:
        print(
            f"WARNING: {run['run']} has "
            f"{duplicate_predictions} duplicate prediction keys. "
            "Keeping the first."
        )

        pred = pred.drop_duplicates(
            "_key",
            keep="first",
        )

    merged = gold.merge(
        pred[["_key"] + SCORE_FIELDS],
        on="_key",
        how="left",
        suffixes=("_gold", "_pred"),
        indicator=True,
    )

    matched = merged[
        merged["_merge"] == "both"
    ].copy()

    if matched.empty:
        raise ValueError(
            f"No predictions matched for {run['run']}."
        )

    row = {
        "run": run["run"],
        "use_rag": run["use_rag"],
        "prediction_file": str(pred_path),
        "n_gold": len(gold),
        "n_pred": len(pred),
        "n_matched": len(matched),
        "n_missing_predictions": int(
            (merged["_merge"] == "left_only").sum()
        ),
        "matching_key":
            "chunk_id + contaminant + concern_type",
    }

    field_matches = []

    for field in SCORE_FIELDS:
        y_true = matched[
            f"{field}_gold"
        ].apply(
            lambda value: normalize_label(
                value,
                field,
            )
        )

        y_pred = matched[
            f"{field}_pred"
        ].apply(
            lambda value: normalize_label(
                value,
                field,
            )
        )

        scores = safe_metrics(
            y_true,
            y_pred,
        )

        correct = y_true == y_pred
        field_matches.append(
            correct.rename(field)
        )

        for metric_name, metric_value in scores.items():
            row[
                f"{field}_{metric_name}"
            ] = metric_value

        row[f"{field}_n_correct"] = int(
            correct.sum()
        )

        row[f"{field}_n_classes"] = int(
            y_true.nunique()
        )

    field_matches = pd.concat(
        field_matches,
        axis=1,
    )

    row["env_source_exact_match"] = (
        field_matches[
            "environment_or_facility_location"
        ]
        & field_matches["source_context"]
    ).mean()

    row["all_fields_exact_match"] = (
        field_matches.all(axis=1).mean()
    )

    # -----------------------------------------------------
    # Tailings and waste-rock class performance
    # -----------------------------------------------------

    source_true = matched[
        "source_context_gold"
    ].apply(
        lambda value: normalize_label(
            value,
            "source_context",
        )
    )

    source_pred = matched[
        "source_context_pred"
    ].apply(
        lambda value: normalize_label(
            value,
            "source_context",
        )
    )

    for short_name, label in SOURCE_CLASSES.items():
        add_source_class_metrics(
            row=row,
            y_true=source_true,
            y_pred=source_pred,
            short_name=short_name,
            label=label,
        )

    row["tailings_predicted_as_waste_rock"] = int(
        (
            (source_true == "downstream of tailings")
            & (source_pred == "downstream of waste rock")
        ).sum()
    )

    row["waste_rock_predicted_as_tailings"] = int(
        (
            (source_true == "downstream of waste rock")
            & (source_pred == "downstream of tailings")
        ).sum()
    )

    # -----------------------------------------------------
    # Broad source-context performance
    # -----------------------------------------------------

    broad_true = matched[
        "source_context_gold"
    ].apply(
        normalize_broad_source_context
    )

    broad_pred = matched[
        "source_context_pred"
    ].apply(
        normalize_broad_source_context
    )

    broad_scores = safe_metrics(
        broad_true,
        broad_pred,
    )

    for metric_name, metric_value in broad_scores.items():
        row[
            f"broad_source_context_{metric_name}"
        ] = metric_value

    broad_matches = field_matches.copy()

    broad_matches["source_context"] = (
        broad_true == broad_pred
    )

    row["env_broad_source_exact_match"] = (
        broad_matches[
            "environment_or_facility_location"
        ]
        & broad_matches["source_context"]
    ).mean()

    row["all_fields_exact_match_broad_source"] = (
        broad_matches.all(axis=1).mean()
    )

    return row


# =========================================================
# Printing
# =========================================================

def print_table(
    df: pd.DataFrame,
    columns: list[str],
    title: str,
) -> None:

    columns = [
        column
        for column in columns
        if column in df.columns
    ]

    print(f"\n{title}:")

    print(
        df[columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )


# =========================================================
# Main
# =========================================================

def main():
    if not GOLD_JSON.exists():
        raise FileNotFoundError(
            f"Gold JSON not found:\n{GOLD_JSON}"
        )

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

        rows.append(
            evaluate_run(
                gold,
                run,
            )
        )

    if not rows:
        raise RuntimeError(
            "No prediction files were evaluated."
        )

    results = pd.DataFrame(rows)

    results.to_csv(
        OUT_CSV,
        index=False,
    )

    print_table(
        results,
        [
            "run",
            "n_matched",
            "n_missing_predictions",
            "measurement_type_accuracy",
            "sample_medium_accuracy",
            "environment_or_facility_location_accuracy",
            "environment_or_facility_location_macro_f1",
            "source_context_accuracy",
            "source_context_macro_f1",
            "year_of_concern_accuracy",
            "env_source_exact_match",
            "all_fields_exact_match",
        ],
        "Overall performance",
    )

    print_table(
        results,
        [
            "run",
            "source_tailings_precision",
            "source_tailings_recall",
            "source_tailings_f1",
            "source_tailings_true_n",
            "source_tailings_predicted_n",
            "source_tailings_tp",
            "source_tailings_fp",
            "source_tailings_fn",
        ],
        "Downstream-of-tailings performance",
    )

    print_table(
        results,
        [
            "run",
            "source_waste_rock_precision",
            "source_waste_rock_recall",
            "source_waste_rock_f1",
            "source_waste_rock_true_n",
            "source_waste_rock_predicted_n",
            "source_waste_rock_tp",
            "source_waste_rock_fp",
            "source_waste_rock_fn",
        ],
        "Downstream-of-waste-rock performance",
    )

    print_table(
        results,
        [
            "run",
            "tailings_predicted_as_waste_rock",
            "waste_rock_predicted_as_tailings",
        ],
        "Tailings versus waste-rock confusion",
    )

    print(
        f"\nSaved full CSV here:\n{OUT_CSV}"
    )


if __name__ == "__main__":
    main()