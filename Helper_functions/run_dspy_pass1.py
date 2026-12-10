# =========================================================
# Function to run Pass 1 from a saved FAISS retriever
# =========================================================

import os
import json
import pickle
import random
import importlib
import numpy as np
import pandas as pd
import csv

from dotenv import load_dotenv
import dspy
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceBgeEmbeddings

from Helper_functions import Small_helper_functions as shf
importlib.reload(shf)

from Helper_functions.Small_helper_functions import dedupe_docs, loads_array_robust


def run_pass1_from_saved_faiss(
    index_dir,
    output_dir,
    signature,
    query="mentions of contaminants",
    model="openai/openai/gpt-oss-120b:together",
    max_tokens=4000,
    temperature=0.0,
    search_kwargs=3500,
    n_keep_after_dedupe=3000,
    embedding_model_name="BAAI/bge-small-en-v1.5",
    seed=42,
    n_threads=None,
    cache=True,
    signature_name=None,
):
    """
    Load a saved FAISS retriever, retrieve pass-1 chunks, run a DSPy signature,
    and save outputs.

    Parameters
    ----------
    index_dir : str
        Folder containing saved FAISS index.
    output_dir : str
        Folder to save outputs.
    signature : DSPy Signature class
        The signature to use with dspy.Predict(...), e.g. sgn_gpt_oss_6.
    query : str
        Retrieval query.
    model : str
        DSPy LM model string.
    max_tokens : int
        Max tokens for the LM.
    temperature : float
        Temperature for the LM.
    search_kwargs : int
        Number of chunks to retrieve from FAISS.
    n_keep_after_dedupe : int
        Number of deduped chunks to keep.
    embedding_model_name : str
        Embedding model for loading FAISS.
    seed : int
        Random seed.
    n_threads : int or None
        Thread count. If None, use OMP_NUM_THREADS or 16.
    cache : bool
        Whether to enable DSPy caching.
    signature_name : str or None
        Optional name to save in metadata. If None, tries signature.__name__.

    Returns
    -------
    dict
        Contains results_df, docs_raw, docs_dedup, errors, retriever, vectorstore.
    """

    # =========================
    # 1. Threading / reproducibility
    # =========================
    if n_threads is None:
        n_threads = int(os.getenv("OMP_NUM_THREADS", "16"))

    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(n_threads)
    os.environ["MKL_NUM_THREADS"] = str(n_threads)
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(n_threads)
    os.environ["NUMEXPR_NUM_THREADS"] = str(n_threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["KMP_BLOCKTIME"] = "0"

    try:
        import torch
        torch.set_num_threads(n_threads)
        torch.set_num_interop_threads(1)
    except Exception:
        pass

    np.random.seed(seed)
    random.seed(seed)

    # =========================
    # 2. Configure DSPy
    # =========================
    load_dotenv()

    key = os.environ["HUGGINGFACE_API_KEY"]

    lm = dspy.LM(
        model=model,
        model_type="chat",
        temperature=temperature,
        max_tokens=max_tokens,
        api_base="https://router.huggingface.co/v1",
        api_key=key,
    )

    dspy.configure(lm=lm, cache=cache)

    # =========================
    # 3. Prepare output paths
    # =========================
    os.makedirs(output_dir, exist_ok=True)

    if signature_name is None:
        signature_name = getattr(signature, "__name__", str(signature))

    docs_raw_pkl = os.path.join(output_dir, "docs_pass1_raw.pkl")
    docs_dedup_pkl = os.path.join(output_dir, "docs_pass1_dedup.pkl")
    results_csv = os.path.join(output_dir, "pass1_results.csv")
    results_pkl = os.path.join(output_dir, "pass1_results.pkl")
    errors_json = os.path.join(output_dir, "pass1_errors.json")

    chunk_audit_jsonl = os.path.join(
        output_dir,
        "pass1_chunk_audit.jsonl"
    )

    # =========================
    # 4. Load saved FAISS retriever
    # =========================
    emb = HuggingFaceBgeEmbeddings(model_name=embedding_model_name)

    vs = FAISS.load_local(
        index_dir,
        emb,
        allow_dangerous_deserialization=True
    )

    search_kwargs = min(vs.index.ntotal // 2, search_kwargs)

    retriever = vs.as_retriever(
        search_type="similarity",
        search_kwargs={"k": search_kwargs}
    )

    failed_pdfs_path = os.path.join(index_dir, "failed_pdfs.json")
    failed_pdfs = json.load(open(failed_pdfs_path, "r", encoding="utf-8")) if os.path.exists(failed_pdfs_path) else []

    print("Loaded retriever.")
    print("INDEX_DIR:", index_dir)
    print("Number of chunks in index:", vs.index.ntotal)
    print("Failed PDFs:", len(failed_pdfs))

    # =========================
    # 5. Retrieve chunks
    # =========================
    docs_raw = retriever.invoke(query)
    print("Number of retrieved raw chunks:", len(docs_raw))

    docs_dedup = dedupe_docs(docs_raw)[:n_keep_after_dedupe]
    print("Number of retrieved deduped chunks:", len(docs_dedup))

    with open(docs_raw_pkl, "wb") as f:
        pickle.dump(docs_raw, f)

    with open(docs_dedup_pkl, "wb") as f:
        pickle.dump(docs_dedup, f)

    # =========================
    # 6. Run Pass 1
    # =========================
    prog = dspy.Predict(signature)

    dfs_p1 = []
    errors = []
    chunk_audit = []

    for chunk_id, doc in enumerate(docs_dedup):
        try:
            meta = getattr(doc, "metadata", {}) or {}
            txt = getattr(doc, "page_content", "") or ""

            source = meta.get("source", "unknown.pdf")
            pdf_name = os.path.basename(source)
            year_pdf = meta.get("year", None)

            try:
                res = prog(text=txt, pdf_name=pdf_name)
            except TypeError:
                res = prog(text=txt)

            # NEW: preserve the original model output
            raw_mentions = getattr(res, "mentions_json", None)

            mentions = loads_array_robust(
                raw_mentions,
                default=[]
            )

            df = pd.DataFrame(mentions)

            # NEW: save an audit record for every successfully processed chunk
            chunk_audit.append(
                {
                    "chunk_id": chunk_id,
                    "pdf_name": pdf_name,
                    "year_pdf": year_pdf,
                    "status": (
                        "records_found"
                        if not df.empty and "contaminant" in df.columns
                        else "no_records"
                    ),
                    "n_mentions": len(mentions),
                    "raw_model_output": (
                        None if raw_mentions is None else str(raw_mentions)
                    ),
                    "text_preview": txt[:500],
                    "error": None,
                }
            )

            
            if chunk_id % 100 == 0:
                print(f"Processed chunk {chunk_id}/{len(docs_dedup)}")

            if df.empty or "contaminant" not in df.columns:
                continue

            for col in ["concern_type", "evidence", "context", "confidence"]:
                if col not in df.columns:
                    df[col] = None

            df.insert(0, "pdf_name", pdf_name)
            df.insert(1, "year_pdf", year_pdf)
            df.insert(2, "chunk_id", chunk_id)
            df.insert(3, "text", txt)

            df = df[
                [
                    "pdf_name",
                    "year_pdf",
                    "chunk_id",
                    "text",
                    "contaminant",
                    "concern_type",
                    "evidence",
                    "context",
                    "confidence",
                ]
            ]

            dfs_p1.append(df)


        except Exception as e:
            # NEW: also record failed chunks in the audit
            chunk_audit.append(
                {
                    "chunk_id": chunk_id,
                    "pdf_name": os.path.basename(
                        (getattr(doc, "metadata", {}) or {}).get(
                            "source", "unknown.pdf"
                        )
                    ),
                    "year_pdf": (
                        getattr(doc, "metadata", {}) or {}
                    ).get("year", None),
                    "status": "error",
                    "n_mentions": 0,
                    "raw_model_output": None,
                    "text_preview": (
                        getattr(doc, "page_content", "") or ""
                    )[:500],
                    "error": str(e),
                }
            )

            errors.append(
                {
                    "chunk_id": chunk_id,
                    "pdf_name": os.path.basename(
                        (getattr(doc, "metadata", {}) or {}).get(
                            "source", "unknown.pdf"
                        )
                    ),
                    "error": str(e),
                }
            )

    # =========================
    # 7. Save outputs
    # =========================
    df_all = pd.concat(dfs_p1, ignore_index=True) if dfs_p1 else pd.DataFrame(
        columns=[
            "pdf_name",
            "year_pdf",
            "chunk_id",
            "text",
            "contaminant",
            "concern_type",
            "evidence",
            "context",
            "confidence",
        ]
    )

    with open(results_pkl, "wb") as f:
        pickle.dump(
            {
                "results_df": df_all,
                "docs_raw": docs_raw,
                "docs_dedup": docs_dedup,
                "errors": errors,
                "failed_pdfs": failed_pdfs,
                "model": model,
                "max_tokens": max_tokens,
                "signature": signature_name,
                "query": query,
                "search_kwargs": search_kwargs,
                "n_keep_after_dedupe": n_keep_after_dedupe,
            },
            f,
        )


    df_all.to_csv(
        results_csv,
        index=False,
        quoting=csv.QUOTE_MINIMAL,
        doublequote=True,
        escapechar="\\",
    )

    with open(errors_json, "w", encoding="utf-8") as f:
        json.dump(errors, f, ensure_ascii=False, indent=2)

    with open(chunk_audit_jsonl, "w", encoding="utf-8") as f:
        for record in chunk_audit:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("\nDone.")
    print("Saved CSV:", results_csv)
    print("Saved PKL:", results_pkl)
    print("Rows in results:", len(df_all))
    print("Errors:", len(errors))
    print("Saved chunk audit:", chunk_audit_jsonl)

    return {
        "results_df": df_all,
        "docs_raw": docs_raw,
        "docs_dedup": docs_dedup,
        "errors": errors,
        "failed_pdfs": failed_pdfs,
        "retriever": retriever,
        "vectorstore": vs,
    }