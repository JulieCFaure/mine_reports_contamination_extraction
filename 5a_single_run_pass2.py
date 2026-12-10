import json
import os
import pickle
import re
from pathlib import Path
from typing import Any

import dspy
import pandas as pd
from dotenv import load_dotenv

from Helper_functions.DSPySignaturesOptimal_Adapted import pass2_signature20
from Helper_functions.Small_helper_functions import loads_array_robust


# =========================================================
# Configuration
# =========================================================

REPO_DIR = Path(__file__).resolve().parent

# INPUT_JSON = (
#     REPO_DIR
#     / "Model_dev_eval"
#     / "Pass_2"
#     / "HVC_split_sets"
#     / "2026_07_13_updated"
#     / "train.json"
# )

# OUTPUT_DIR = REPO_DIR / "outputs" / "pass2_train"

# INPUT_JSON = (
#     REPO_DIR
#     / "Model_dev_eval"
#     / "Pass_2"
#     / "HVC_split_sets"
#     / "2026_07_13_grouped_clean"
#     / "dev.json"
# )

# OUTPUT_DIR = REPO_DIR / "outputs" / "pass2_dev"

INPUT_FILE = Path(
    os.environ.get(
        "PASS2_INPUT_FILE",
        REPO_DIR
        / "outputs"
        / "pass1_batch"
        / "hvc_all"
        / "pass1_gptoss6"
        / "pass1_consolidated_results.csv",
    )
)

OUTPUT_DIR = Path(
    os.environ.get(
        "PASS2_OUTPUT_DIR",
        REPO_DIR
        / "outputs"
        / "pass2_batch"
        / "hvc_all",
    )
)

MODEL = "openai/openai/gpt-oss-120b:together"
MAX_TOKENS = 4000
TEMPERATURE = 0.0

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
# Helpers
# =========================================================

def load_json(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")

    return data

def load_tasks(path: Path) -> list[dict[str, Any]]:
    """
    Load either a Label Studio JSON file or a Pass 1 results CSV.
    """

    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    if path.suffix.casefold() == ".json":
        return load_json(path)

    if path.suffix.casefold() == ".csv":
        df = pd.read_csv(path).fillna("")

        required_columns = {
            "chunk_id",
            "pdf_name",
            "text",
            "contaminant",
            "concern_type",
        }

        missing_columns = required_columns - set(df.columns)

        if missing_columns:
            raise ValueError(
                "Pass 1 CSV is missing required columns: "
                + ", ".join(sorted(missing_columns))
            )

        tasks = []

        for row_id, row in df.iterrows():
            tasks.append({
                "id": row_id,
                "data": row.to_dict(),
            })

        return tasks

    raise ValueError(
        f"Unsupported input type: {path.suffix}"
    )

def get_report_year(data: dict[str, Any]) -> int:
    """
    Retrieve the report year used as year_chunk.

    Prefer year_pdf or year_chunk from the task data. Fall back to
    a four-digit year in the PDF filename.
    """
    candidates = [
        data.get("year_chunk"),
        data.get("year_pdf"),
    ]

    for value in candidates:
        if value is None or str(value).strip() == "":
            continue

        try:
            return int(float(value))
        except (TypeError, ValueError):
            match = re.search(r"\b(?:19|20)\d{2}\b", str(value))
            if match:
                return int(match.group())

    pdf_name = str(data.get("pdf_name", ""))
    match = re.search(r"\b(?:19|20)\d{2}\b", pdf_name)

    if match:
        return int(match.group())

    raise ValueError(
        "Could not determine year_chunk for "
        f"chunk_id={data.get('chunk_id')}, "
        f"pdf_name={data.get('pdf_name')}"
    )


def parse_mentions(raw_output: Any) -> list[dict[str, Any]]:
    """
    Convert the DSPy mentions_json output to a list of dictionaries.
    """
    if isinstance(raw_output, list):
        parsed = raw_output
    elif isinstance(raw_output, dict):
        parsed = [raw_output]
    else:
        parsed = loads_array_robust(
            raw_output,
            default=[],
        )

    if isinstance(parsed, dict):
        parsed = [parsed]

    if not isinstance(parsed, list):
        return []

    return [
        item
        for item in parsed
        if isinstance(item, dict)
    ]


def serialize_raw_output(raw_output: Any) -> str:
    if raw_output is None:
        return ""

    if isinstance(raw_output, str):
        return raw_output

    return json.dumps(
        raw_output,
        ensure_ascii=False,
    )


def empty_prediction_row(
    row_id: int,
    task: dict[str, Any],
    error: str = "",
) -> dict[str, Any]:
    data = task.get("data", {})

    row = {
        "row_id": row_id,
        "task_id": task.get("id"),
        "chunk_id": data.get("chunk_id"),
        "pdf_name": data.get("pdf_name", ""),
        "year_pdf": data.get("year_pdf", ""),
        "contaminant": data.get("contaminant", ""),
        "concern_type": data.get("concern_type", ""),
        "text": data.get("text", ""),
        "pred_mentions_json": "",
        "error": error,
    }

    for field in OUTPUT_FIELDS:
        row[field] = ""

    return row


# =========================================================
# Configure DSPy
# =========================================================

load_dotenv()

api_key = os.environ.get("HUGGINGFACE_API_KEY")

if not api_key:
    raise RuntimeError(
        "HUGGINGFACE_API_KEY was not found in the environment."
    )

lm = dspy.LM(
    model=MODEL,
    model_type="chat",
    temperature=TEMPERATURE,
    max_tokens=MAX_TOKENS,
    api_base="https://router.huggingface.co/v1",
    api_key=api_key,
)

# Disable cache for a clean evaluation run.
dspy.configure(
    lm=lm,
    cache=False,
)

predictor = dspy.Predict(pass2_signature20)


# =========================================================
# Run Pass 2
# =========================================================

tasks = load_tasks(INPUT_FILE)

results = []
errors = []

print(f"Loaded {len(tasks)} tasks from:")
print(INPUT_FILE)

for row_id, task in enumerate(tasks):
    data = task.get("data", {})

    try:
        text = str(data.get("text", ""))
        contaminant = str(data.get("contaminant", ""))
        concern_type = str(data.get("concern_type", ""))
        year_chunk = get_report_year(data)

        if not text:
            raise ValueError("Task has no chunk text.")

        if not contaminant:
            raise ValueError("Task has no contaminant.")

        if not concern_type:
            raise ValueError("Task has no concern_type.")

        prediction = predictor(
            text=text,
            year_chunk=year_chunk,
            contaminant=contaminant,
            concern_type=concern_type,
        )

        raw_output = getattr(
            prediction,
            "mentions_json",
            "",
        )

        mentions = parse_mentions(raw_output)

        # Signature 5 should return exactly one object.
        first_mention = mentions[0] if mentions else {}

        row = {
            "row_id": row_id,
            "task_id": task.get("id"),
            "chunk_id": data.get("chunk_id"),
            "pdf_name": data.get("pdf_name", ""),
            "year_pdf": data.get("year_pdf", year_chunk),
            "contaminant": contaminant,
            "concern_type": concern_type,
            "text": text,
            "pred_mentions_json": serialize_raw_output(raw_output),
            "error": "",
        }

        for field in OUTPUT_FIELDS:
            row[field] = first_mention.get(field, "")

        results.append(row)

        if len(mentions) > 1:
            print(
                f"Warning: row {row_id} returned "
                f"{len(mentions)} objects; using the first."
            )

    except Exception as exc:
        error_record = {
            "row_id": row_id,
            "task_id": task.get("id"),
            "chunk_id": data.get("chunk_id"),
            "contaminant": data.get("contaminant", ""),
            "concern_type": data.get("concern_type", ""),
            "error": str(exc),
        }

        errors.append(error_record)

        results.append(
            empty_prediction_row(
                row_id=row_id,
                task=task,
                error=str(exc),
            )
        )

        print(
            f"Error on row {row_id}, "
            f"chunk {data.get('chunk_id')}: {exc}"
        )

    if row_id % 50 == 0:
        print(f"Processed row {row_id}/{len(tasks)}")


# =========================================================
# Save results
# =========================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

results_csv = OUTPUT_DIR / "pass2_results.csv"
results_pkl = OUTPUT_DIR / "pass2_results.pkl"
errors_json = OUTPUT_DIR / "pass2_errors.json"

results_df = pd.DataFrame(results)

ordered_columns = [
    "row_id",
    "task_id",
    "chunk_id",
    "pdf_name",
    "year_pdf",
    "contaminant",
    "concern_type",
    "text",
    *OUTPUT_FIELDS,
    "pred_mentions_json",
    "error",
]

# Ensure every expected column exists.
for column in ordered_columns:
    if column not in results_df.columns:
        results_df[column] = ""

results_df = results_df[ordered_columns]

results_df.to_csv(
    results_csv,
    index=False,
)

with results_pkl.open("wb") as file:
    pickle.dump(
        {
            "results_df": results_df,
            "errors": errors,
            "input_file": str(INPUT_FILE),
            "model": MODEL,
            "signature": pass2_signature20.__name__,
            "max_tokens": MAX_TOKENS,
            "temperature": TEMPERATURE,
        },
        file,
    )

with errors_json.open("w", encoding="utf-8") as file:
    json.dump(
        errors,
        file,
        indent=2,
        ensure_ascii=False,
    )


print("\nDone.")
print(f"Saved CSV: {results_csv}")
print(f"Saved PKL: {results_pkl}")
print(f"Saved errors: {errors_json}")
print(f"Rows in results: {len(results_df)}")
print(f"Errors: {len(errors)}")