# run_pass3ab_simple.py

import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
import dspy

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceBgeEmbeddings

from Small_helper_functions import (
    dedupe_docs,
    get_doc_page_number,
    call_prog_with_retries,
    _add_evidence_match,
)

from DSPySignaturesOptimal_Adapted import OreThroughput, StripRatio, TailingsProduction


# =========================
# SETTINGS
# =========================

INDEX_DIR = "./faiss_hvc_all_index"

QUERY_3A = "ore production mill throughput processing rate ore processed ore milled mine production plan tonnes per day tonnes per year"
QUERY_3B = "strip ratio stripping ratio waste rock production waste mined waste rock tonnes mine production"
QUERY_3F = "tailings ratio tailings to ore ratio tailings production factor annual tailings production total tailings production tailings produced tailings generated tonnes tailings tailings mass tailings tonnage"

K = 1500
MAX_CHUNKS = 1000   # increase later after checking test output

OUT_DIR_3A = Path("./outputs/pass3a")
OUT_DIR_3B = Path("./outputs/pass3b")
OUT_DIR_3F = Path("./outputs/pass3f")

OUT_DIR_3A.mkdir(parents=True, exist_ok=True)
OUT_DIR_3B.mkdir(parents=True, exist_ok=True)
OUT_DIR_3F.mkdir(parents=True, exist_ok=True)

OUT_CSV_3A = OUT_DIR_3A / "pass3a_ore_throughput.csv"
OUT_CSV_3B = OUT_DIR_3B / "pass3b_strip_ratio.csv"
OUT_CSV_3F = OUT_DIR_3F / "pass3f_tailings_production.csv"


# =========================
# DSPy SETUP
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
# LOAD RETRIEVER
# =========================

emb = HuggingFaceBgeEmbeddings(model_name="BAAI/bge-small-en-v1.5")

vs = FAISS.load_local(
    INDEX_DIR,
    emb,
    allow_dangerous_deserialization=True
)

retriever = vs.as_retriever(
    search_type="similarity",
    search_kwargs={"k": K}
)


# =========================
# HELPER FUNCTION
# =========================

def run_pass(docs, prog, pass_name, query):
    rows = []

    for chunk_id, doc in enumerate(docs):
        meta = getattr(doc, "metadata", {}) or {}
        text = getattr(doc, "page_content", "") or ""

        pdf_path = meta.get("source", "unknown.pdf")
        pdf_name = os.path.basename(pdf_path)

        print(f"[{pass_name}] {chunk_id + 1}/{len(docs)} | {pdf_name}")

        try:
            res = call_prog_with_retries(prog, text=text)

            value = getattr(res, "value", "")

            rows.append({
                "pdf_name": pdf_name,
                "pdf_path": pdf_path,
                "year_pdf": meta.get("year", None),
                "page_number": get_doc_page_number(doc),
                "chunk_id": chunk_id,
                "query": query,
                "chunk_text": text,

                "presence": str(value).strip() != "",
                "value": value,
                "value_type": getattr(res, "value_type", ""),
                "location": getattr(res, "location", ""),
                "evidence": getattr(res, "evidence", ""),
                "confidence": getattr(res, "confidence", None),
                "reasoning": getattr(res, "reasoning", ""),

                "error": "",
            })

        except Exception as e:
            rows.append({
                "pdf_name": pdf_name,
                "pdf_path": pdf_path,
                "year_pdf": meta.get("year", None),
                "page_number": get_doc_page_number(doc),
                "chunk_id": chunk_id,
                "query": query,
                "chunk_text": text,

                "presence": False,
                "value": "",
                "value_type": "",
                "location": "",
                "evidence": "",
                "confidence": None,
                "reasoning": "",

                "error": f"{type(e).__name__}: {str(e)[:200]}",
            })

    df = pd.DataFrame(rows)
    df = _add_evidence_match(df)

    return df


# =========================
# RETRIEVE CHUNKS
# =========================

print("Retrieving pass 3a chunks...")
print(QUERY_3A)

docs_raw_3a = retriever.invoke(QUERY_3A)
docs_3a = dedupe_docs(docs_raw_3a)[:MAX_CHUNKS]

print(f"Pass 3a raw chunks: {len(docs_raw_3a)}")
print(f"Pass 3a chunks after dedupe: {len(docs_3a)}")


print("\nRetrieving pass 3b chunks...")
print(QUERY_3B)

docs_raw_3b = retriever.invoke(QUERY_3B)
docs_3b = dedupe_docs(docs_raw_3b)[:MAX_CHUNKS]

print(f"Pass 3b raw chunks: {len(docs_raw_3b)}")
print(f"Pass 3b chunks after dedupe: {len(docs_3b)}")

print("\nRetrieving pass 3f chunks...")
print(QUERY_3F)

docs_raw_3f = retriever.invoke(QUERY_3F)
docs_3f = dedupe_docs(docs_raw_3f)[:MAX_CHUNKS]

print(f"Pass 3f raw chunks: {len(docs_raw_3f)}")
print(f"Pass 3f chunks after dedupe: {len(docs_3f)}")


# =========================
# PASS 3A
# =========================

print("\nRunning pass 3a: ore throughput")

prog_3a = dspy.Predict(OreThroughput)

df_3a = run_pass(
    docs=docs_3a,
    prog=prog_3a,
    pass_name="pass3a",
    query=QUERY_3A,
)

df_3a.to_csv(OUT_CSV_3A, index=False)

print(f"Saved pass 3a: {OUT_CSV_3A}")
print(f"Rows: {len(df_3a)}")
print("Non-empty values:")
print(df_3a["presence"].value_counts(dropna=False))


# =========================
# PASS 3B
# =========================

print("\nRunning pass 3b: strip ratio")

prog_3b = dspy.Predict(StripRatio)

df_3b = run_pass(
    docs=docs_3b,
    prog=prog_3b,
    pass_name="pass3b",
    query=QUERY_3B,
)

df_3b.to_csv(OUT_CSV_3B, index=False)

print(f"Saved pass 3b: {OUT_CSV_3B}")
print(f"Rows: {len(df_3b)}")
print("Non-empty values:")
print(df_3b["presence"].value_counts(dropna=False))


print("\nDone.")

# =========================
# PASS 3F
# =========================

print("\nRunning pass 3f: tailings production")

prog_3f = dspy.Predict(TailingsProduction)

df_3f = run_pass(
    docs=docs_3f,
    prog=prog_3f,
    pass_name="pass3f",
    query=QUERY_3F,
)

df_3f.to_csv(OUT_CSV_3F, index=False)

print(f"Saved pass 3f: {OUT_CSV_3F}")
print(f"Rows: {len(df_3f)}")
print("Non-empty values:")
print(df_3f["presence"].value_counts(dropna=False))