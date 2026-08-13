# To run from the repository root:
#
# cd ~/GWF_NLP_Code
#
# nohup /home/EAWAG/faurejul/.conda/envs/GWF_NLP/bin/python \
# Model_dev_eval/Pass_2/run_eval_batch_runs.py \
# > Model_dev_eval/Pass_2/run_eval_batch_runs.log 2>&1 &
#
# To check whether it is running:
#
# ps -fu $USER | grep run_eval_batch_runs.py


import os

import dspy
import pandas as pd
from dotenv import load_dotenv

from eval_function import evaluate_signature


# Change this import if the file containing your Pass 2
# signatures has a different filename.
#
# Do not include ".py" in the module name.
from DSPySignaturesOptimal_Adapted import (
    pass2_signature6,
    pass2_signature7,
    pass2_signature8,
    pass2_signature9,
    pass2_signature10,
    pass2_signature11,
)


load_dotenv()


# =========================================================
# Dataset
# =========================================================

DATA_PATH = (
    "Model_dev_eval/Pass_2/"
    "split_sets/2026_07_03_updated/dev.json"
)


# =========================================================
# Output folder
# =========================================================

OUTDIR = (
    "Model_dev_eval/Pass_2/"
    "Performance_results/batch_runs_dev_signatures"
)

os.makedirs(
    OUTDIR,
    exist_ok=True,
)


# =========================================================
# Signature registry
# =========================================================

SIG_MAP = {
    "pass2_signature6": pass2_signature6,
    "pass2_signature7": pass2_signature7,
    "pass2_signature8": pass2_signature8,
    "pass2_signature9": pass2_signature9,
    "pass2_signature10": pass2_signature10,
    "pass2_signature11": pass2_signature11,
}


# =========================================================
# Fixed model
# =========================================================

hf_key = os.environ["HUGGINGFACE_API_KEY"]

LM_NAME = "gptoss120b_together_4000t"

LM = dspy.LM(
    model="openai/openai/gpt-oss-120b:together",
    model_type="chat",
    temperature=0.0,
    max_tokens=4000,
    api_base="https://router.huggingface.co/v1",
    api_key=hf_key,
)


# =========================================================
# Runs
#
# Same model, same dataset, same Predict method.
# Only the signature changes.
# =========================================================

RUNS = [
    {
        "sig_name": sig_name,
        "use_cot": False,
    }
    for sig_name in SIG_MAP
]


# =========================================================
# Names used in the wide summary table
# =========================================================

FIELD_PREFIXES = {
    "measurement_type": "measurement",
    "sample_medium": "medium",
    "environment_or_facility_location": "environment",
    "source_context": "source",
    "seasonality": "seasonality",
    "year_of_concern": "year",
}


# =========================================================
# Run every signature
# =========================================================

summary_rows = []

for run_number, run_cfg in enumerate(
    RUNS,
    start=1,
):
    sig_name = run_cfg["sig_name"]
    use_cot = run_cfg["use_cot"]

    sig_cls = SIG_MAP[sig_name]

    mode = (
        "cot"
        if use_cot
        else "predict"
    )

    run_name = (
        f"{LM_NAME}__{sig_name}__{mode}"
    )

    print(
        f"\n===== Run {run_number}/{len(RUNS)}: "
        f"{run_name} ====="
    )

    try:
        result = evaluate_signature(
            signature_cls=sig_cls,
            lm=LM,
            tasks_or_path=DATA_PATH,
            signature_config={
                "signature_name": sig_name,
                "lm_name": LM_NAME,
                "mode": mode,
            },
            run_name=run_name,
            use_cot=use_cot,
        )

        metrics = result["metrics"]
        df = result["df"]
        df_pred = result["df_pred"]

        # -------------------------------------------------
        # Save detailed row-level outputs
        # -------------------------------------------------
        df.to_csv(
            os.path.join(
                OUTDIR,
                f"{run_name}_df.csv",
            ),
            index=False,
        )

        df_pred.to_csv(
            os.path.join(
                OUTDIR,
                f"{run_name}_df_pred.csv",
            ),
            index=False,
        )

        # -------------------------------------------------
        # Save field-level metrics
        # -------------------------------------------------
        field_metric_rows = []

        for field, field_values in metrics["fields"].items():
            field_metric_rows.append({
                "field": field,
                **field_values,
            })

        field_metrics_df = pd.DataFrame(
            field_metric_rows
        )

        field_metrics_df.to_csv(
            os.path.join(
                OUTDIR,
                f"{run_name}_field_metrics.csv",
            ),
            index=False,
        )

        # -------------------------------------------------
        # Save per-class metrics
        # -------------------------------------------------
        per_class_df = pd.DataFrame(
            metrics["per_class_rows"]
        )

        per_class_df.to_csv(
            os.path.join(
                OUTDIR,
                f"{run_name}_per_class.csv",
            ),
            index=False,
        )

        # -------------------------------------------------
        # Build one summary row for this signature
        # -------------------------------------------------
        summary = metrics["summary"]
        year_range = metrics["year_range"]

        summary_row = {
            "run_name": run_name,
            "lm_name": LM_NAME,
            "signature_name": sig_name,
            "mode": mode,

            "n_samples": summary["n_samples"],
            "parse_success_rate": (
                summary["parse_success_rate"]
            ),

            "core_mean_accuracy": (
                summary["core_mean_accuracy"]
            ),
            "core_mean_macro_f1": (
                summary["core_mean_macro_f1"]
            ),

            "rag_mean_accuracy": (
                summary["rag_mean_accuracy"]
            ),
            "rag_mean_macro_f1": (
                summary["rag_mean_macro_f1"]
            ),

            "core_exact_match": (
                summary["core_exact_match"]
            ),
            "rag_fields_exact_match": (
                summary["rag_fields_exact_match"]
            ),

            "rows_all_fields_correct": (
                summary["rows_all_fields_correct"]
            ),
            "all_fields_exact_match": (
                summary["all_fields_exact_match"]
            ),

            "n_gold_year_ranges": (
                year_range["n_gold_ranges"]
            ),
            "n_predicted_year_ranges": (
                year_range["n_predicted_ranges"]
            ),
            "n_exact_year_ranges": (
                year_range["n_exact_ranges"]
            ),

            "year_range_presence_rate": (
                year_range["range_presence_rate"]
            ),
            "year_range_exact_match": (
                year_range["range_exact_match"]
            ),
            "year_range_start_accuracy": (
                year_range["range_start_accuracy"]
            ),
            "year_range_end_accuracy": (
                year_range["range_end_accuracy"]
            ),
        }

        # -------------------------------------------------
        # Add every field's metrics as columns
        # -------------------------------------------------
        for field, prefix in FIELD_PREFIXES.items():
            field_values = metrics["fields"][field]

            summary_row[f"{prefix}_n_correct"] = (
                field_values["n_correct"]
            )

            summary_row[f"{prefix}_accuracy"] = (
                field_values["accuracy"]
            )

            summary_row[
                f"{prefix}_macro_precision"
            ] = field_values["macro_precision"]

            summary_row[
                f"{prefix}_macro_recall"
            ] = field_values["macro_recall"]

            summary_row[f"{prefix}_macro_f1"] = (
                field_values["macro_f1"]
            )

            summary_row[
                f"{prefix}_weighted_f1"
            ] = field_values["weighted_f1"]

        summary_rows.append(
            summary_row
        )

        print({
            "signature": sig_name,
            "measurement_accuracy":
                summary_row["measurement_accuracy"],
            "medium_accuracy":
                summary_row["medium_accuracy"],
            "environment_accuracy":
                summary_row["environment_accuracy"],
            "source_accuracy":
                summary_row["source_accuracy"],
            "seasonality_accuracy":
                summary_row["seasonality_accuracy"],
            "year_accuracy":
                summary_row["year_accuracy"],
            "all_fields_exact_match":
                summary_row["all_fields_exact_match"],
        })

    except Exception as error:
        print(
            f"FAILED: {run_name} -> "
            f"{type(error).__name__}: {error}"
        )

        summary_rows.append({
            "run_name": run_name,
            "lm_name": LM_NAME,
            "signature_name": sig_name,
            "mode": mode,
            "error": str(error),
        })


# =========================================================
# Save combined summary table
# =========================================================

summary_df = pd.DataFrame(
    summary_rows
)

summary_path = os.path.join(
    OUTDIR,
    "summary_metrics.csv",
)

summary_df.to_csv(
    summary_path,
    index=False,
)


# =========================================================
# Print selected columns
# =========================================================

print("\nDone.")
print(f"Summary saved to: {summary_path}\n")

display_columns = [
    "signature_name",
    "measurement_accuracy",
    "measurement_macro_f1",
    "medium_accuracy",
    "medium_macro_f1",
    "environment_accuracy",
    "environment_macro_f1",
    "source_accuracy",
    "source_macro_f1",
    "seasonality_accuracy",
    "seasonality_macro_f1",
    "year_accuracy",
    "year_macro_f1",
    "year_range_exact_match",
    "core_exact_match",
    "all_fields_exact_match",
    "parse_success_rate",
]

available_columns = [
    column
    for column in display_columns
    if column in summary_df.columns
]

print(
    summary_df[
        available_columns
    ].to_string(
        index=False,
        float_format=lambda value: f"{value:.3f}",
    )
)