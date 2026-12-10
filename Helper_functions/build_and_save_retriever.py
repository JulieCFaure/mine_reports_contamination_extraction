import os
import json

from .build_retriever import build_retriever
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceBgeEmbeddings


def build_and_save_retriever(
    data_dir,
    index_dir,
    search_kwargs,
    chunk_size=1000,
    chunk_overlap=200,
    skip_first_pages=1,
    top_frac=0.1,
    bottom_frac=0.1,
    max_threads=16
):
    # set max threads
    N = max_threads
    os.environ["OMP_NUM_THREADS"] = str(N)
    os.environ["OPENBLAS_NUM_THREADS"] = str(N)
    os.environ["MKL_NUM_THREADS"] = str(N)
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(N)
    os.environ["NUMEXPR_NUM_THREADS"] = str(N)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["KMP_BLOCKTIME"] = "0"

    try:
        import torch
        torch.set_num_threads(N)
        torch.set_num_interop_threads(1)
    except Exception:
        pass

    # build retriever
    build_retriever_obj = build_retriever(
        data_dir=data_dir,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        num_chunks_to_return=search_kwargs,
        skip_first_pages=skip_first_pages,
        top_frac=top_frac,
        bottom_frac=bottom_frac,
    )

    retriever = build_retriever_obj.retriever_system
    failed_pdfs = build_retriever_obj.failed_pdfs

    # save vectorstore
    vs = retriever.vectorstore
    os.makedirs(index_dir, exist_ok=True)
    vs.save_local(index_dir)

    # save failed pdfs
    with open(os.path.join(index_dir, "failed_pdfs.json"), "w", encoding="utf-8") as f:
        json.dump(failed_pdfs, f, ensure_ascii=False, indent=2)

    print("Retriever saved to:", index_dir)
    print("Number of chunks in index:", vs.index.ntotal)
    print("Number of failed PDFs:", len(failed_pdfs))

    return retriever, failed_pdfs