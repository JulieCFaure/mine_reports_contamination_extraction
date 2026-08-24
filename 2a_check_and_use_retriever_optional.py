from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import FAISS
import json
import os
from Small_helper_functions import dedupe_docs
from pathlib import Path
import pandas as pd

### inputs:
INDEX_DIR = "faiss_indexes_NEW/faiss_6581f71e18456f001bc7a3c4_index"
search_kwargs = 10
# query = "Production Waste Rock table"
# queries = [
#     "Production Waste Rock Appendix mg/kg aqua regia ICP-MS",
#     "Production Waste Rock Elements by Aqua Regia Digestion ICP-MS",
#     "Production waste rock blast hole chip composites mg/kg",
#     "Statistical summary of geochemical analysis results waste samples waste rock",
#     "Production Waste Rock Acid-Base Accounting Elements by Aqua Regia",
#     "Appendix Production Waste Rock Locality Month Al As Cu Mo Se U mg/kg",
#     "solid sample monitoring data production waste rock mg/kg",
#     "waste rock samples collected as blast hole chip composites",
# ]
queries = ["Ptarmigan Lake dowsntream"]


emb = HuggingFaceBgeEmbeddings(model_name="BAAI/bge-small-en-v1.5")

vs = FAISS.load_local(INDEX_DIR, emb, allow_dangerous_deserialization=True)
retriever_hvcc_all = vs.as_retriever(
    search_type="similarity",
    search_kwargs={"k": search_kwargs}
)

failed_pdfs = json.load(open(os.path.join(INDEX_DIR, "failed_pdfs.json"))) if os.path.exists(os.path.join(INDEX_DIR, "failed_pdfs.json")) else []

# -----------------------------
# Retrieve chunks from all queries
# -----------------------------
chunks_raw = []

for q in queries:
    print(f"Retrieving query: {q}")
    docs = retriever_hvcc_all.invoke(q)

    # optional: remember which query retrieved the chunk first
    for d in docs:
        d.metadata["retrieval_query"] = q

    chunks_raw.extend(docs)

deduped = dedupe_docs(chunks_raw)

print("Total chunks in FAISS:")
print(vs.index.ntotal)

print("Total raw retrieved chunks:")
print(len(chunks_raw))

print("Total retriever after deduplications:")
print(len(deduped))

print("Total failed pdfs:")
print(len(failed_pdfs))


# -----------------------------
# check first 100 chunks
# -----------------------------
for i, doc in enumerate(deduped[:100], 1):
    meta = getattr(doc, "metadata", {}) or {}
    text = getattr(doc, "page_content", "") or ""

    print("\n" + "="*80)
    print(f"CHUNK {i}")
    print(f"PDF: {os.path.basename(meta.get('source', 'unknown.pdf'))}")
    print(f"PAGE: {meta.get('page', 'NA')}")
    print(f"QUERY: {meta.get('retrieval_query', '')}")
    print("-"*80)
    print(text.strip())
    print("="*80)


# -----------------------------
# Save deduped chunks
# -----------------------------
Path("outputs/retriever_uses").mkdir(parents=True, exist_ok=True)

def human_page(meta):
    page = meta.get("page", "")
    try:
        return int(page) + 1
    except Exception:
        return page

pd.DataFrame([
    {
        "text": d.page_content,
        "pdf_name": os.path.basename(d.metadata.get("source", "unknown.pdf")),
        "page_number": human_page(d.metadata),
        **d.metadata
    }
    for d in deduped
]).to_csv("outputs/retriever_uses/deduped_chunks.csv", index=False)

