import os
import sys
from pathlib import Path

import pandas as pd
import dspy
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import FAISS


# =========================
# Paths and settings
# =========================

ROOT = Path(__file__).resolve().parent.parent.parent

# Allow imports from the repository root.
sys.path.insert(0, str(ROOT))

from Helper_functions.DSPySignaturesOptimal_Adapted import UpdateLocationWithRAG11

INPUT_CSV = Path(os.environ.get(
    "RAG_INPUT_CSV",
    ROOT / "outputs/pass2_test/all_mines/pass2_results.csv",
))

OUTPUT_CSV = Path(os.environ.get(
    "RAG_OUTPUT_CSV",
    ROOT / "outputs/pass2_test/all_mines/pass2_results_afterRAG.csv",
))

INDEX_ROOT = ROOT / "faiss_indexes"
K = int(os.environ.get("RAG_K", "100"))


# =========================
# Allowed labels
# =========================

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
    label.casefold(): label for label in ALLOWED_ENVIRONMENT
}

SOURCE_LOOKUP = {
    label.casefold(): label for label in ALLOWED_SOURCE_CONTEXT
}

UNCERTAIN = {"", "unknown", "unknown / needs rag"}


# =========================
# Helpers
# =========================

def clean(value):
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def needs_review(value):
    return clean(value).casefold() in UNCERTAIN


def build_query(row):
    return (
        clean(row.get("rag_query_location", ""))
        or clean(row.get("concern_location_name", ""))
    )


# =========================
# Main
# =========================

def main():
    if INPUT_CSV.resolve() == OUTPUT_CSV.resolve():
        raise ValueError("Input and output paths must be different.")

    if K < 1:
        raise ValueError("RAG_K must be at least 1.")

    df = pd.read_csv(
        INPUT_CSV,
        dtype=str,
        keep_default_na=False,
    )

    required = {
        "mine_id",
        "text",
        "contaminant",
        "concern_type",
        "environment_or_facility_location",
        "source_context",
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing input columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("Input CSV is empty.")

    mine_ids = df["mine_id"].map(clean)

    if mine_ids.eq("").any():
        raise ValueError("Some rows have no mine_id.")

    if "error" in df.columns:
        failed = df["error"].map(clean).ne("")
        if failed.any():
            raise ValueError(
                f"{int(failed.sum())} rows have pre-RAG errors."
            )

    # Validate all mine indexes before calling the model.
    index_paths = {}

    for mine_id in mine_ids.unique():
        if (
            mine_id in {".", ".."}
            or "/" in mine_id
            or "\\" in mine_id
        ):
            raise ValueError(f"Invalid mine_id: {mine_id!r}")

        index_dir = INDEX_ROOT / f"faiss_{mine_id}_index"

        for filename in ["index.faiss", "index.pkl"]:
            if not (index_dir / filename).is_file():
                raise FileNotFoundError(
                    f"Missing index file: {index_dir / filename}"
                )

        index_paths[mine_id] = index_dir

    # Preserve original predictions.
    df["environment_or_facility_location_beforeRAG"] = (
        df["environment_or_facility_location"]
    )
    df["source_context_beforeRAG"] = df["source_context"]

    for column in [
        "rag_query_used",
        "rag_status",
        "rag_proposed_environment",
        "rag_proposed_source_context",
        "rag_reasoning",
    ]:
        df[column] = ""

    # Same model and signature as the Cadia script.
    load_dotenv(ROOT / ".env")

    api_key = os.environ.get("HUGGINGFACE_API_KEY")
    if not api_key:
        raise RuntimeError("HUGGINGFACE_API_KEY was not found.")

    lm = dspy.LM(
        model="openai/openai/gpt-oss-120b:together",
        model_type="chat",
        temperature=0.0,
        max_tokens=2000,
        api_base="https://router.huggingface.co/v1",
        api_key=api_key,
    )

    dspy.configure(lm=lm, cache=True)
    predictor = dspy.Predict(UpdateLocationWithRAG11)

    embeddings = HuggingFaceBgeEmbeddings(
        model_name="BAAI/bge-small-en-v1.5"
    )

    print(
        f"Loaded {len(df)} rows from {mine_ids.nunique()} mines.",
        flush=True,
    )

    # Process by mine, but update the original DataFrame positions.
    # Only one mine's index is held in memory at a time.
    for mine_id, group in df.groupby(mine_ids, sort=True):
        print(
            f"\n=== {mine_id}: {len(group)} rows ===",
            flush=True,
        )

        vectorstore = None

        for index in group.index:
            row = df.loc[index]

            current_environment = clean(
                row["environment_or_facility_location"]
            )
            current_source = clean(row["source_context"])

            environment_needs_review = needs_review(
                current_environment
            )
            source_needs_review = needs_review(current_source)

            if not (
                environment_needs_review or source_needs_review
            ):
                df.at[index, "rag_status"] = "not needed"
                continue

            query = build_query(row)
            df.at[index, "rag_query_used"] = query

            if not query:
                df.at[index, "rag_status"] = "no location query"
                continue

            # Load this mine's index only when retrieval is needed.
            if vectorstore is None:
                vectorstore = FAISS.load_local(
                    str(index_paths[mine_id]),
                    embeddings,
                    allow_dangerous_deserialization=True,
                )
                print(
                    f"Indexed chunks: {vectorstore.index.ntotal}",
                    flush=True,
                )

            try:
                documents = vectorstore.similarity_search(
                    query,
                    k=K,
                )

                retrieved_context = "\n\n".join(
                    clean(document.page_content)
                    for document in documents
                    if clean(document.page_content)
                )

                if not retrieved_context:
                    df.at[index, "rag_status"] = (
                        "no retrieved context"
                    )
                    continue

                result = predictor(
                    contaminant=clean(row["contaminant"]),
                    concern_type=clean(row["concern_type"]),
                    original_chunk=clean(row["text"]),
                    location_query=query,
                    retrieved_context=retrieved_context,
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

                df.at[index, "rag_proposed_environment"] = (
                    raw_environment
                )
                df.at[index, "rag_proposed_source_context"] = (
                    raw_source
                )
                df.at[index, "rag_reasoning"] = reasoning

                proposed_environment = ENVIRONMENT_LOOKUP.get(
                    raw_environment.casefold(), ""
                )
                proposed_source = SOURCE_LOOKUP.get(
                    raw_source.casefold(), ""
                )

                invalid_fields = []
                if not proposed_environment:
                    invalid_fields.append("environment")
                if not proposed_source:
                    invalid_fields.append("source_context")

                # Preserve the Cadia script's validation rule:
                # both proposals must be valid.
                if invalid_fields:
                    df.at[index, "rag_status"] = (
                        "invalid output: " + ", ".join(invalid_fields)
                    )
                    print(
                        f"Row {index}: {df.at[index, 'rag_status']}",
                        flush=True,
                    )
                    continue

                changed = False

                # Only update fields that were blank or unknown.
                if environment_needs_review:
                    df.at[
                        index, "environment_or_facility_location"
                    ] = proposed_environment
                    changed |= (
                        proposed_environment != current_environment
                    )

                if source_needs_review:
                    df.at[index, "source_context"] = proposed_source
                    changed |= proposed_source != current_source

                df.at[index, "rag_status"] = (
                    "updated" if changed else "no change"
                )

                print(
                    f"Row {index}: {query} -> "
                    f"{df.at[index, 'environment_or_facility_location']}"
                    f" | {df.at[index, 'source_context']}",
                    flush=True,
                )
                print(f"  Reasoning: {reasoning}", flush=True)

            except Exception as error:
                df.at[index, "rag_status"] = f"error: {error}"
                print(f"Row {index}: error: {error}", flush=True)

        del vectorstore

    # Save ONE combined CSV, in the original input row order.
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)

    print(f"\nSaved {len(df)} rows to:\n{OUTPUT_CSV}", flush=True)
    print("\nRAG status counts:", flush=True)
    print(df["rag_status"].value_counts(dropna=False), flush=True)

    problems = df["rag_status"].str.startswith(
        ("error:", "invalid output:")
    )
    if problems.any():
        print(
            f"\nReview {int(problems.sum())} rows with "
            "errors or invalid outputs.",
            flush=True,
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()