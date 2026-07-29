import os
import pandas as pd
import dspy

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceBgeEmbeddings

from DSPySignaturesOptimal_Adapted import OreThroughput2
from DSPySignaturesOptimal_Adapted import WRProduction2
from Small_helper_functions import dedupe_docs


def run_ore_throughput(
    index_dir,
    output_dir,
    query="ore throughput mill throughput processing rate",
    search_kwargs=500,
    n_keep_after_dedupe=None,
    model="openai/openai/gpt-oss-120b:together",
    max_tokens=1000,
):
    """
    Load a saved FAISS index, retrieve and deduplicate chunks,
    run OreThroughput2, and return a DataFrame.

    Nothing is saved yet.
    """

    # Configure DSPy
    load_dotenv()

    lm = dspy.LM(
        model=model,
        model_type="chat",
        temperature=0.0,
        max_tokens=max_tokens,
        api_base="https://router.huggingface.co/v1",
        api_key=os.environ["HUGGINGFACE_API_KEY"],
    )

    dspy.configure(lm=lm)

    # Load FAISS
    embeddings = HuggingFaceBgeEmbeddings(
        model_name="BAAI/bge-small-en-v1.5"
    )

    vectorstore = FAISS.load_local(
        index_dir,
        embeddings,
        allow_dangerous_deserialization=True,
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": search_kwargs},
    )

    # Retrieve and deduplicate
    docs_raw = retriever.invoke(query)
    docs_dedup = dedupe_docs(docs_raw)

    if n_keep_after_dedupe is not None:
        docs_dedup = docs_dedup[:n_keep_after_dedupe]

    print("Raw chunks:", len(docs_raw))
    print("Deduplicated chunks:", len(docs_dedup))

    # Run DSPy
    predictor = dspy.Predict(OreThroughput2)
    rows = []
    chunk_check_rows = []

    for chunk_id, doc in enumerate(docs_dedup):

        metadata = doc.metadata or {}
        text = doc.page_content or ""
        report_year = metadata.get("year")

        pdf_name = os.path.basename(
            metadata.get("source", "unknown.pdf")
        )

        try:
            report_year = metadata.get("year")

            result = predictor(
                text=text,
                report_year=report_year,
            )

            records = result.records or []

            chunk_check_rows.append({
                "pdf_name": pdf_name,
                "year_pdf": report_year,
                "page": metadata.get("page"),
                "chunk_id": chunk_id,
                "text": text,
                "n_records_returned": len(records),
                "status": "records_found" if records else "no_records",
                "error": "",
            })

            for record in records:
                rows.append({
                    "pdf_name": os.path.basename(
                        metadata.get("source", "unknown.pdf")
                    ),
                    "year_pdf": metadata.get("year"),
                    "page": metadata.get("page"),
                    "chunk_id": chunk_id,
                    "text": text,
                    "area": record.area,
                    "material": record.material,
                    "planned_vs_actual": record.planned_vs_actual,
                    "value_verbatim": record.value_verbatim,
                    "number_only": record.number_only,
                    "unit_only": record.unit_only,
                    "year": record.year,
                    "evidence": record.evidence,
                    "confidence": record.confidence,
                    "reasoning": record.reasoning,
                    "error": "",
                })

        except Exception as e:
            chunk_check_rows.append({
                "pdf_name": os.path.basename(
                    metadata.get("source", "unknown.pdf")
                ),
                "year_pdf": metadata.get("year"),
                "page": metadata.get("page"),
                "chunk_id": chunk_id,
                "text": text,
                "n_records_returned": 0,
                "status": "error",
                "error": str(e),
            })
            rows.append({
                "pdf_name": os.path.basename(
                    metadata.get("source", "unknown.pdf")
                ),
                "year_pdf": metadata.get("year"),
                "page": metadata.get("page"),
                "chunk_id": chunk_id,
                "text": text,
                "area": None,
                "material": None,
                "planned_vs_actual": None,
                "value_verbatim": None,
                "number_only": None,
                "unit_only": None,
                "year": None,
                "evidence": None,
                "confidence": None,
                "reasoning": None,
                "error": str(e),
            })


    results_df = pd.DataFrame(rows)

    #save csv
    os.makedirs(output_dir, exist_ok=True)

    output_csv = os.path.join(
        output_dir,
        "ore_throughput_results.csv",
    )

    results_df.to_csv(output_csv, index=False)

    print("Done. Rows returned:", len(results_df))

    chunk_check_df = pd.DataFrame(chunk_check_rows)

    chunk_check_path = os.path.join(
        output_dir,
        "retrieved_chunks_check.csv",
    )

    chunk_check_df.to_csv(chunk_check_path, index=False)

    print("Saved chunk check:", chunk_check_path)

    return results_df

def run_waste_rock_production(
    index_dir,
    output_dir,
    query="waste rock production waste rock disposal waste tonnes",
    search_kwargs=500,
    n_keep_after_dedupe=None,
    model="openai/openai/gpt-oss-120b:together",
    max_tokens=1000,
):
    """
    Load a saved FAISS index, retrieve and deduplicate chunks,
    run WRProduction2, save the results, and return a DataFrame.
    """

    # Configure DSPy
    load_dotenv()

    lm = dspy.LM(
        model=model,
        model_type="chat",
        temperature=0.0,
        max_tokens=max_tokens,
        api_base="https://router.huggingface.co/v1",
        api_key=os.environ["HUGGINGFACE_API_KEY"],
    )

    dspy.configure(lm=lm)

    # Load FAISS
    embeddings = HuggingFaceBgeEmbeddings(
        model_name="BAAI/bge-small-en-v1.5"
    )

    vectorstore = FAISS.load_local(
        index_dir,
        embeddings,
        allow_dangerous_deserialization=True,
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": search_kwargs},
    )

    # Retrieve and deduplicate
    docs_raw = retriever.invoke(query)
    docs_dedup = dedupe_docs(docs_raw)

    if n_keep_after_dedupe is not None:
        docs_dedup = docs_dedup[:n_keep_after_dedupe]

    print("Raw chunks:", len(docs_raw))
    print("Deduplicated chunks:", len(docs_dedup))

    # Run DSPy
    predictor = dspy.Predict(WRProduction2)
    rows = []
    chunk_check_rows = []

    for chunk_id, doc in enumerate(docs_dedup):

        metadata = doc.metadata or {}
        text = doc.page_content or ""
        report_year = metadata.get("year")
        pdf_name = os.path.basename(
            metadata.get("source", "unknown.pdf")
        )

        try:
            result = predictor(
                text=text,
                report_year=report_year,
            )

            records = result.records or []

            chunk_check_rows.append({
                "pdf_name": pdf_name,
                "year_pdf": report_year,
                "page": metadata.get("page"),
                "chunk_id": chunk_id,
                "text": text,
                "n_records_returned": len(records),
                "status": "records_found" if records else "no_records",
                "error": "",
            })

            for record in records:
                rows.append({
                    "pdf_name": pdf_name,
                    "year_pdf": report_year,
                    "page": metadata.get("page"),
                    "chunk_id": chunk_id,
                    "text": text,
                    "area": record.area,
                    "planned_vs_actual": record.planned_vs_actual,
                    "value_verbatim": record.value_verbatim,
                    "number_only": record.number_only,
                    "unit_only": record.unit_only,
                    "year": record.year,
                    "evidence": record.evidence,
                    "confidence": record.confidence,
                    "reasoning": record.reasoning,
                    "error": "",
                })

        except Exception as e:
            chunk_check_rows.append({
                "pdf_name": pdf_name,
                "year_pdf": report_year,
                "page": metadata.get("page"),
                "chunk_id": chunk_id,
                "text": text,
                "n_records_returned": 0,
                "status": "error",
                "error": str(e),
            })
            rows.append({
                "pdf_name": pdf_name,
                "year_pdf": report_year,
                "page": metadata.get("page"),
                "chunk_id": chunk_id,
                "text": text,
                "area": None,
                "planned_vs_actual": None,
                "value_verbatim": None,
                "number_only": None,
                "unit_only": None,
                "year": None,
                "evidence": None,
                "confidence": None,
                "reasoning": None,
                "error": str(e),
            })

    results_df = pd.DataFrame(rows)

    # Save CSV
    os.makedirs(output_dir, exist_ok=True)

    output_csv = os.path.join(
        output_dir,
        "waste_rock_production_results.csv",
    )

    results_df.to_csv(output_csv, index=False)

    print("Done. Rows returned:", len(results_df))
    print("Saved CSV:", output_csv)

    chunk_check_df = pd.DataFrame(chunk_check_rows)

    chunk_check_path = os.path.join(
        output_dir,
        "retrieved_chunks_check.csv",
    )

    chunk_check_df.to_csv(chunk_check_path, index=False)

    print("Saved chunk check:", chunk_check_path)

    return results_df


import os
import pandas as pd
import dspy

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceBgeEmbeddings

from DSPySignaturesOptimal_Adapted import TailingsProduction2
from Small_helper_functions import dedupe_docs


def run_tailings_production(
    index_dir,
    output_dir,
    query="tailings production tailings generated tailings disposal tonnes",
    search_kwargs=500,
    n_keep_after_dedupe=None,
    model="openai/openai/gpt-oss-120b:together",
    max_tokens=1000,
):
    """
    Load a saved FAISS index, retrieve and deduplicate chunks,
    run TailingsProduction2, save the results, and return a DataFrame.
    """

    # Configure DSPy
    load_dotenv()

    lm = dspy.LM(
        model=model,
        model_type="chat",
        temperature=0.0,
        max_tokens=max_tokens,
        api_base="https://router.huggingface.co/v1",
        api_key=os.environ["HUGGINGFACE_API_KEY"],
    )

    dspy.configure(lm=lm)

    # Load FAISS
    embeddings = HuggingFaceBgeEmbeddings(
        model_name="BAAI/bge-small-en-v1.5"
    )

    vectorstore = FAISS.load_local(
        index_dir,
        embeddings,
        allow_dangerous_deserialization=True,
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": search_kwargs},
    )

    # Retrieve and deduplicate
    docs_raw = retriever.invoke(query)
    docs_dedup = dedupe_docs(docs_raw)

    if n_keep_after_dedupe is not None:
        docs_dedup = docs_dedup[:n_keep_after_dedupe]

    print("Raw chunks:", len(docs_raw))
    print("Deduplicated chunks:", len(docs_dedup))

    # Run DSPy
    predictor = dspy.Predict(TailingsProduction2)
    rows = []
    chunk_check_rows = []

    for chunk_id, doc in enumerate(docs_dedup):

        metadata = doc.metadata or {}
        text = doc.page_content or ""
        report_year = metadata.get("year")
        pdf_name = os.path.basename(
            metadata.get("source", "unknown.pdf")
        )

        try:
            result = predictor(
                text=text,
                report_year=report_year,
            )

            records = result.records or []

            chunk_check_rows.append({
                "pdf_name": pdf_name,
                "year_pdf": report_year,
                "page": metadata.get("page"),
                "chunk_id": chunk_id,
                "text": text,
                "n_records_returned": len(records),
                "status": "records_found" if records else "no_records",
                "error": "",
            })

            for record in records:
                rows.append({
                    "pdf_name": pdf_name,
                    "year_pdf": report_year,
                    "page": metadata.get("page"),
                    "chunk_id": chunk_id,
                    "text": text,
                    "area": record.area,
                    "planned_vs_actual": record.planned_vs_actual,
                    "value_verbatim": record.value_verbatim,
                    "number_only": record.number_only,
                    "unit_only": record.unit_only,
                    "year": record.year,
                    "evidence": record.evidence,
                    "confidence": record.confidence,
                    "reasoning": record.reasoning,
                    "error": "",
                })

        except Exception as e:
            chunk_check_rows.append({
                "pdf_name": pdf_name,
                "year_pdf": report_year,
                "page": metadata.get("page"),
                "chunk_id": chunk_id,
                "text": text,
                "n_records_returned": 0,
                "status": "error",
                "error": str(e),
            })
            rows.append({
                "pdf_name": pdf_name,
                "year_pdf": report_year,
                "page": metadata.get("page"),
                "chunk_id": chunk_id,
                "text": text,
                "area": None,
                "planned_vs_actual": None,
                "value_verbatim": None,
                "number_only": None,
                "unit_only": None,
                "year": None,
                "evidence": None,
                "confidence": None,
                "reasoning": None,
                "error": str(e),
            })

    results_df = pd.DataFrame(rows)

    # Save CSV
    os.makedirs(output_dir, exist_ok=True)

    output_csv = os.path.join(
        output_dir,
        "tailings_production_results.csv",
    )

    results_df.to_csv(output_csv, index=False)

    print("Done. Rows returned:", len(results_df))
    print("Saved CSV:", output_csv)

    chunk_check_df = pd.DataFrame(chunk_check_rows)

    chunk_check_path = os.path.join(
        output_dir,
        "retrieved_chunks_check.csv",
    )

    chunk_check_df.to_csv(chunk_check_path, index=False)

    print("Saved chunk check:", chunk_check_path)

    return results_df