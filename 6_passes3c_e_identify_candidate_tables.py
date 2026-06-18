import os
import re
import argparse
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
import dspy

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceBgeEmbeddings

from Small_helper_functions import get_doc_page_number, call_prog_with_retries


# =========================
# TERMINAL ARGUMENTS
# =========================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--k",
    type=int,
    default=700,
    help="Number of chunks to retrieve from FAISS."
)

parser.add_argument(
    "--max-llm-rows",
    type=int,
    default=250,
    help="Number of unique PDF-pages to classify with DSPy."
)

args = parser.parse_args()

K = args.k
MAX_LLM_ROWS = args.max_llm_rows


# =========================
# SETTINGS
# =========================

INDEX_DIR = "./faiss_hvc_all_index"

QUERY = "production tailings geochemical analysis metal concentrations mg/kg ppm"

OUT_DIR = Path("./outputs/table_candidates_dspy")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_CSV = OUT_DIR / f"tailings_one_query_k{K}_llm{MAX_LLM_ROWS}_classified.csv"


# =========================
# DSPy setup
# =========================

load_dotenv()
os.environ["TOKENIZERS_PARALLELISM"] = "false"

lm = dspy.LM(
    model="openai/openai/gpt-oss-120b:together",
    model_type="chat",
    temperature=0.0,
    max_tokens=800,
    api_base="https://router.huggingface.co/v1",
    api_key=os.environ["HUGGINGFACE_API_KEY"],
)

dspy.configure(lm=lm, cache=True)


# =========================
# Simple classifier
# =========================

class TailingsPageClassifier(dspy.Signature):
    """
    Classify whether this retrieved text is useful for extracting tailings chemistry data.

    We want:
    - production tailings solid chemistry/content
    - tailings metal concentrations in mg/kg, ppm, %, etc.
    - reclaimed tailings sediment chemistry
    - tailings seepage/leachate/water chemistry, if clearly tailings-related

    We do NOT want:
    - air/dust-only pages
    - dam safety only
    - permit/guideline limits only
    - lab QC only: blank, duplicate, reference, spike, SRM
    - foliar/tissue samples
    - soil-only samples
    - generic tailings management pages with no extractable chemistry data

    Do not extract values. Only classify the page/chunk.
    """

    text: str = dspy.InputField()

    keep: str = dspy.OutputField(desc="yes, no, or uncertain")
    candidate_type: str = dspy.OutputField(
        desc="tailings_solid_content, tailings_sediment_content, tailings_water_or_seepage, lab_qc, not_tailings_data, or uncertain"
    )
    priority: str = dspy.OutputField(desc="high, medium, low, exclude, or uncertain")
    table_title: str = dspy.OutputField(desc="visible table title if present, otherwise blank")
    reason: str = dspy.OutputField(desc="short reason")


prog = dspy.Predict(TailingsPageClassifier)


# =========================
# Load FAISS
# =========================

emb = HuggingFaceBgeEmbeddings(model_name="BAAI/bge-small-en-v1.5")
vs = FAISS.load_local(INDEX_DIR, emb, allow_dangerous_deserialization=True)

retriever = vs.as_retriever(
    search_type="similarity",
    search_kwargs={"k": K}
)


# =========================
# Helper functions
# =========================

def clean_text(x, n=5000):
    x = str(x or "")
    x = re.sub(r"\s+", " ", x).strip()
    return x[:n]


def get_pdf_info(doc):
    meta = getattr(doc, "metadata", {}) or {}
    source = meta.get("source", "unknown.pdf")
    return os.path.basename(source), source, meta.get("year", "")


def has_units(text):
    return bool(
        re.search(
            r"\bmg/kg\b|\bmg/L\b|\bug/L\b|\bµg/L\b|\bppm\b|%",
            text,
            re.IGNORECASE
        )
    )


def has_table_words(text):
    return bool(
        re.search(
            r"\bTable\b|\bSample ID\b|\bAnalyte\b|\bResult\b|\bMean\b|\bAverage\b|\bRange\b",
            text,
            re.IGNORECASE
        )
    )


def get_out(res, field):
    return str(getattr(res, field, "") or "").strip()


# =========================
# Retrieve one query
# =========================

print(f"Retrieving query:")
print(QUERY)
print(f"K = {K}")

docs = retriever.invoke(QUERY)

pages = {}

for rank, doc in enumerate(docs, start=1):
    pdf_name, pdf_path, year_pdf = get_pdf_info(doc)
    page_number = get_doc_page_number(doc)
    text = clean_text(getattr(doc, "page_content", ""))

    key = (pdf_name, page_number)

    # Deduplicate by PDF + page.
    # If the same page appears more than once, keep the longer text.
    if key not in pages or len(text) > len(pages[key]["text"]):
        pages[key] = {
            "pdf_name": pdf_name,
            "pdf_path": pdf_path,
            "year_pdf": year_pdf,
            "page_number": page_number,
            "best_rank": rank,
            "query": QUERY,
            "has_units": has_units(text),
            "has_table_words": has_table_words(text),
            "text": text,
        }

df = pd.DataFrame(list(pages.values()))

if df.empty:
    print("No retrieved pages found.")
    raise SystemExit

# Put likely table/data pages first
df = df.sort_values(
    ["has_units", "has_table_words", "best_rank"],
    ascending=[False, False, True]
).reset_index(drop=True)

n_to_classify = min(MAX_LLM_ROWS, len(df))

print(f"Retrieved chunks: {len(docs)}")
print(f"Unique PDF-pages after deduplication: {len(df)}")
print(f"Classifying first {n_to_classify} rows with DSPy...")


# =========================
# Classify with DSPy
# =========================

rows = []

for i, row in df.iterrows():
    row = row.to_dict()

    if i < n_to_classify:
        try:
            res = call_prog_with_retries(prog, text=row["text"])

            row["llm_keep"] = get_out(res, "keep")
            row["llm_candidate_type"] = get_out(res, "candidate_type")
            row["llm_priority"] = get_out(res, "priority")
            row["llm_table_title"] = get_out(res, "table_title")
            row["llm_reason"] = get_out(res, "reason")

        except Exception as e:
            row["llm_keep"] = "error"
            row["llm_candidate_type"] = "error"
            row["llm_priority"] = "error"
            row["llm_table_title"] = ""
            row["llm_reason"] = f"{type(e).__name__}: {str(e)[:200]}"
    else:
        row["llm_keep"] = ""
        row["llm_candidate_type"] = ""
        row["llm_priority"] = ""
        row["llm_table_title"] = ""
        row["llm_reason"] = ""

    rows.append(row)


out_df = pd.DataFrame(rows)

priority_order = {
    "high": 1,
    "medium": 2,
    "uncertain": 3,
    "low": 4,
    "exclude": 5,
    "error": 6,
    "": 7,
}

out_df["priority_order"] = (
    out_df["llm_priority"]
    .astype(str)
    .str.lower()
    .map(priority_order)
    .fillna(9)
)

out_df = out_df.sort_values(
    ["priority_order", "has_units", "has_table_words", "best_rank"],
    ascending=[True, False, False, True]
)

out_df.to_csv(OUT_CSV, index=False)

print()
print("Saved:")
print(OUT_CSV)

print("\nPriority counts:")
print(out_df["llm_priority"].value_counts(dropna=False))

print("\nCandidate type counts:")
print(out_df["llm_candidate_type"].value_counts(dropna=False))