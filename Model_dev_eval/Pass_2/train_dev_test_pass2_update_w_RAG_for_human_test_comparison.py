import os
from pathlib import Path

import dspy
import pandas as pd
from dotenv import load_dotenv

from Helper_functions.DSPySignaturesOptimal_Adapted import UpdateLocationWithRAG11


# =========================================================
# Paths
# =========================================================

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parents[1]

INPUT_CSV = (
    REPO_DIR
    / "outputs"
    / "pass2_test"
    / "human_perf_test"
    / "pass2_results.csv"
)

OUTPUT_CSV = (
    REPO_DIR
    / "outputs"
    / "pass2_test"
    / "human_perf_test"
    / "pass2_results_human_context.csv"
)

CONTEXT_TXT = (
    REPO_DIR
    / "Model_dev_eval"
    / "Pass_2"
    / "human_perf_test"
    / "location_RAG_info.txt"
)


# =========================================================
# Allowed labels
# =========================================================

ALLOWED_ENVIRONMENT = {
    "creek or river or lake",
    "groundwater / monitoring well",
    "seepage",
    "tailings facility",
    "waste rock / waste dumps",
    "pit",
    "permitted discharge site",
    "broad mine site / plant site",
    "unknown / needs RAG",
    "not applicable",
}

ALLOWED_SOURCE_CONTEXT = {
    "downstream of tailings",
    "downstream of waste rock",
    "downstream of both tailings and waste rock",
    "downstream of unspecified mine influence",
    "upstream of mine influence / reference site",
    "near mine influence",
    "away from mine influence",
    "unknown / needs RAG",
    "not applicable",
}

ENVIRONMENT_LOOKUP = {
    label.casefold(): label
    for label in ALLOWED_ENVIRONMENT
}

SOURCE_CONTEXT_LOOKUP = {
    label.casefold(): label
    for label in ALLOWED_SOURCE_CONTEXT
}

UNKNOWN_LABELS = {
    "",
    "unknown",
    "unknown / needs rag",
}


# =========================================================
# Helpers
# =========================================================

def clean(value):
    """Convert missing values to a stripped string."""
    if pd.isna(value):
        return ""
    return str(value).strip()


def build_query(row):
    """Prefer the Pass 2 query, then the concern location."""
    query = clean(row.get("rag_query_location", ""))

    if query:
        return query

    return clean(row.get("concern_location_name", ""))


def canonical_environment(value):
    return ENVIRONMENT_LOOKUP.get(
        clean(value).casefold(), ""
    )


def canonical_source_context(value):
    return SOURCE_CONTEXT_LOOKUP.get(
        clean(value).casefold(), ""
    )


def needs_rag_review(environment, source_context):
    """Review when either field is unknown or blank."""
    return (
        clean(environment).casefold() in UNKNOWN_LABELS
        or clean(source_context).casefold() in UNKNOWN_LABELS
    )


# =========================================================
# Load all context supplied to human annotators
# =========================================================

if not CONTEXT_TXT.exists():
    raise FileNotFoundError(
        f"Context file not found: {CONTEXT_TXT}"
    )

human_context = CONTEXT_TXT.read_text(
    encoding="utf-16"
)

if not human_context.strip():
    raise ValueError("The context file is empty.")

print("Context file:", CONTEXT_TXT)
print(
    f"Full context length: {len(human_context):,} characters"
)


# =========================================================
# Configure DSPy
# =========================================================

load_dotenv()

api_key = os.environ.get("HUGGINGFACE_API_KEY")

if not api_key:
    raise RuntimeError(
        "HUGGINGFACE_API_KEY was not found."
    )

lm = dspy.LM(
    model="openai/openai/gpt-oss-120b:together",
    model_type="chat",
    temperature=0.0,
    max_tokens=2000,
    api_base="https://router.huggingface.co/v1",
    api_key=api_key,
)

dspy.configure(
    lm=lm,
    cache=True,
)

predictor = dspy.Predict(UpdateLocationWithRAG11)


# =========================================================
# Load original Pass 2 results
# =========================================================

if not INPUT_CSV.exists():
    raise FileNotFoundError(
        f"Input CSV not found: {INPUT_CSV}"
    )

df = pd.read_csv(INPUT_CSV).fillna("")

print("Input CSV:", INPUT_CSV)
print("Rows:", len(df))


# =========================================================
# Preserve original values and add audit columns
# =========================================================

df["environment_or_facility_location_beforeRAG"] = (
    df["environment_or_facility_location"]
)

df["source_context_beforeRAG"] = df["source_context"]

df["rag_query_used"] = ""
df["rag_status"] = ""
df["rag_proposed_environment"] = ""
df["rag_proposed_source_context"] = ""
df["rag_reasoning"] = ""
df["rag_context_source"] = str(CONTEXT_TXT)


# =========================================================
# Review using the complete human-provided context
# =========================================================

for index, row in df.iterrows():

    current_environment = clean(
        row["environment_or_facility_location"]
    )
    current_source = clean(row["source_context"])

    if not needs_rag_review(
        current_environment,
        current_source,
    ):
        df.at[index, "rag_status"] = "not needed"
        continue

    query = build_query(row)
    df.at[index, "rag_query_used"] = query

    # Same eligibility rule as the original RAG script.
    if not query:
        df.at[index, "rag_status"] = "no location query"
        continue

    try:
        # Pass the entire text file on every eligible call.
        result = predictor(
            contaminant=clean(row["contaminant"]),
            concern_type=clean(row["concern_type"]),
            original_chunk=clean(row["text"]),
            location_query=query,
            retrieved_context=human_context,
            current_environment=current_environment,
            current_source_context=current_source,
        )

        raw_environment = clean(
            result.environment_or_facility_location
        )
        raw_source = clean(result.source_context)
        reasoning = clean(
            getattr(result, "reasoning", "")
        )

        # Save raw proposals for auditing.
        df.at[index, "rag_proposed_environment"] = (
            raw_environment
        )
        df.at[index, "rag_proposed_source_context"] = (
            raw_source
        )
        df.at[index, "rag_reasoning"] = reasoning

        # Validate both proposed labels.
        proposed_environment = canonical_environment(
            raw_environment
        )
        proposed_source = canonical_source_context(
            raw_source
        )

        invalid_fields = []

        if not proposed_environment:
            invalid_fields.append("environment")

        if not proposed_source:
            invalid_fields.append("source_context")

        if invalid_fields:
            df.at[index, "rag_status"] = (
                "invalid output: "
                + ", ".join(invalid_fields)
            )

            print(
                f"Invalid output on row {index}: "
                f"{', '.join(invalid_fields)}"
            )
            continue

        # -------------------------------------------------
        # Update only the fields that were unknown
        # -------------------------------------------------

        environment_needs_review = (
            current_environment.casefold()
            in UNKNOWN_LABELS
        )

        source_needs_review = (
            current_source.casefold()
            in UNKNOWN_LABELS
        )

        environment_changed = False
        source_changed = False

        if environment_needs_review:
            df.at[
                index,
                "environment_or_facility_location",
            ] = proposed_environment

            environment_changed = (
                proposed_environment != current_environment
            )

        if source_needs_review:
            df.at[
                index,
                "source_context",
            ] = proposed_source

            source_changed = (
                proposed_source != current_source
            )

        df.at[index, "rag_status"] = (
            "updated"
            if environment_changed or source_changed
            else "no change"
        )

        print(
            f"Row {index}: {query} -> "
            f"{proposed_environment} | {proposed_source}"
        )
        print(f"  Reasoning: {reasoning}")

    except Exception as error:
        df.at[index, "rag_status"] = f"error: {error}"
        print(f"Error on row {index}: {error}")


# =========================================================
# Save separate results
# =========================================================

OUTPUT_CSV.parent.mkdir(
    parents=True,
    exist_ok=True,
)

df.to_csv(
    OUTPUT_CSV,
    index=False,
)

print("\nDone.")
print("Saved:", OUTPUT_CSV)

print("\nRAG status counts:")
print(df["rag_status"].value_counts(dropna=False))