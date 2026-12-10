from pathlib import Path
import json
import math
import pickle
import random
import re


# Settings
ROOT = Path(__file__).resolve().parent.parent.parent

INPUT_PKL = (
    ROOT / "outputs" / "pass1_batch" / "Cadia"
    / "pass1_gptoss6" / "docs_pass1_dedup.pkl"
)

OUTDIR = (
    ROOT / "Model_dev_eval" / "Pass_1"
    / "Cadia_mine_test" / "test_sets_pre_label"
)

OUTPUT_JSON = OUTDIR / "deduped_100_Cadia_seed43.json"

MINE_ID = "Cadia"
N_SAMPLES = 100
RANDOM_SEED = 43

TEXT_KEYS = ("page_content", "text", "chunk_text", "content", "chunk")


# Helpers
def clean(value):
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def first(mapping, keys):
    for key in keys:
        value = clean(mapping.get(key))
        if value:
            return value
    return ""


def as_records(value):
    if isinstance(value, list):
        return value
    # Supports a pandas DataFrame if stored in the pickle.
    if hasattr(value, "columns") and hasattr(value, "to_dict"):
        return value.to_dict("records")
    return None


def extract_docs(obj):
    records = as_records(obj)
    if records is not None:
        return records

    if isinstance(obj, tuple):
        for item in obj:
            records = as_records(item)
            if records is not None:
                return records

    if isinstance(obj, dict):
        for key in (
            "docs", "documents", "deduped_docs",
            "docs_pass1_dedup", "data",
        ):
            records = as_records(obj.get(key))
            if records is not None:
                return records

        # Also supports dictionaries keyed by document ID.
        values = list(obj.values())
        if values and all(
            hasattr(value, "page_content")
            or (
                isinstance(value, dict)
                and any(key in value for key in TEXT_KEYS)
            )
            for value in values
        ):
            return values

    raise ValueError(
        f"Unrecognized pickle structure: {type(obj).__name__}"
    )


def get_text_and_metadata(doc):
    if hasattr(doc, "page_content"):
        metadata = getattr(doc, "metadata", {}) or {}
        return clean(doc.page_content), metadata

    if isinstance(doc, dict):
        metadata = dict(doc)
        nested = doc.get("metadata")
        if isinstance(nested, dict):
            metadata.update(nested)
        return first(doc, TEXT_KEYS), metadata

    if isinstance(doc, str):
        return clean(doc), {}

    raise ValueError(f"Unrecognized document type: {type(doc).__name__}")


# Load the pre-filtering chunk pool
if not INPUT_PKL.is_file():
    raise FileNotFoundError(f"Input file not found:\n{INPUT_PKL}")

with INPUT_PKL.open("rb") as f:
    docs = extract_docs(pickle.load(f))

print(f"Loaded {len(docs):,} records from:\n{INPUT_PKL}")


# Match your all-mines script: deduplicate by normalized text
rows = []
seen = set()

for index, doc in enumerate(docs):
    text, metadata = get_text_and_metadata(doc)

    if not text:
        continue

    key = text.lower()
    if key in seen:
        continue
    seen.add(key)

    source = first(
        metadata,
        ("pdf_name", "filename", "file_name", "source", "path"),
    )

    rows.append({
        "mine_id": MINE_ID,
        "pdf_name": source.replace("\\", "/").split("/")[-1],
        "year_pdf": first(
            metadata, ("year_pdf", "pdf_year", "report_year", "year")
        ),
        "page": first(metadata, ("page", "page_number", "page_num")),
        "chunk_id": (
            first(metadata, ("chunk_id", "chunk_index", "id"))
            or f"{MINE_ID}_{index}"
        ),
        "text": text,
    })

print(f"Unique non-empty chunks available: {len(rows):,}")

if len(rows) < N_SAMPLES:
    raise ValueError(
        f"Requested {N_SAMPLES} chunks, but only {len(rows)} are available."
    )


# Uniform random sample without replacement
sampled = random.Random(RANDOM_SEED).sample(rows, N_SAMPLES)

tasks = []
for rank, row in enumerate(sampled, start=1):
    tasks.append({
        "data": {
            "sample_id": (
                f"deduped_{MINE_ID}_seed{RANDOM_SEED}_{rank:03d}"
            ),
            "sample_type": "deduped_random_Cadia",
            "sample_rank": rank,
            **row,
        }
    })


# Save without overwriting an existing sample
OUTDIR.mkdir(parents=True, exist_ok=True)

with OUTPUT_JSON.open("x", encoding="utf-8") as f:
    json.dump(tasks, f, indent=2, ensure_ascii=False)

print(f"\nTasks sampled: {len(tasks)}")
print(f"Random seed: {RANDOM_SEED}")
print(f"Saved:\n{OUTPUT_JSON}")
PY