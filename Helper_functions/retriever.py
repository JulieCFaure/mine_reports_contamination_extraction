from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import FAISS
from collections import Counter
import os, glob
import fitz
from langchain_core.documents import Document

class Retriever:
    def __init__(self):
        self.huggingface_embeddings = None
        pass

    # note that here we could use some way to detect if there is some text that is repeating: 
    # def _remove_repeated_lines(self, documents, min_frac: float = 0.30, max_len: int = 140):
    #     """
    #     Remove lines that repeat across many documents (often headers/footers).
    #     Assumes loader returns one Document per page (common).
    #     """
    #     n = max(len(documents), 1)
    #     counts = Counter()

    #     # count normalized lines (unique per doc to avoid double-counting)
    #     for doc in documents:
    #         seen = set()
    #         for ln in doc.page_content.splitlines():
    #             ln2 = self._norm_line(ln)
    #             if not ln2 or len(ln2) > max_len:
    #                 continue
    #             seen.add(ln2)
    #         counts.update(seen)

    #     repeated = {ln for ln, c in counts.items() if (c / n) >= min_frac}

    #     # remove repeated lines
    #     for doc in documents:
    #         kept = []
    #         for ln in doc.page_content.splitlines():
    #             ln2 = self._norm_line(ln)
    #             if ln2 in repeated:
    #                 continue
    #             kept.append(ln)
    #         doc.page_content = "\n".join(kept)

    #     return documents

# this used to be the homework loadDocuments
    # def loadDocuments(self, data_dir):
    #     '''
    #     Load the PDFs using Langchain's PDF Directory Loader (see imported package above)
        
    #     Args:
    #         data_dir: String path of folder location of PDFs to load

    #     Returns:
    #         documents: list of langchain documents
    #     '''
    #     loader = PyPDFDirectoryLoader(data_dir)
    #     return loader.load()

# this is the updated one to remove the first pages and header and footer (roughly - note this is just based on locaiton in the PDF, so some PDFs might look different and some headers and footers migth stay)
    def loadDocuments(self, data_dir, skip_first_pages, top_frac, bottom_frac):
        pdf_paths = glob.glob(os.path.join(data_dir, "**", "*.pdf"), recursive=True)
        docs = []
        failed_pdfs = []

        for pdf_path in pdf_paths:
            # skip empty or broken PDFs
            try:
                if os.path.getsize(pdf_path) == 0:
                    continue
                pdf = fitz.open(pdf_path)
            except Exception:
                failed_pdfs.append(pdf_path)
                continue

            year = os.path.basename(os.path.dirname(pdf_path))

            for pno in range(skip_first_pages, pdf.page_count):
                page = pdf[pno]
                H = page.rect.height
                top_y = H * top_frac
                bot_y = H * (1 - bottom_frac)

                text_parts = []
                for x0, y0, x1, y1, text, *_ in page.get_text("blocks"):
                    if not text or not isinstance(text, str):
                        continue
                    if y1 <= top_y:      # header area
                        continue
                    if y0 >= bot_y:      # footer area
                        continue
                    text_parts.append(text.strip())

                page_text = "\n".join(text_parts).strip()
                if page_text:
                    docs.append(Document(page_content=page_text,
                                        metadata={"source": pdf_path, "page": pno, "year": year}))

            pdf.close()

        return docs, failed_pdfs        


    def splitDocuments(self, documents, chunk_size=700, chunk_overlap=50):
        '''
        Split the loaded documents into smaller chunks. 
        To pass the local test, use RecursiveCharacterTextSplitter
        You are free to explore other text_splitters to achieve the best score when answering the RAG Questions.
        You may find this documentation helpful:
        https://python.langchain.com/api_reference/text_splitters/base/langchain_text_splitters.base.TextSplitter.html 
        
        Args:
            documents: list of langchain documents
            chunk_size: int, number of characters in a chunk
            chunk_overlap: int, number of characters overlapping between adjacent chunks
        
        Returns:
            document_chunks: list of langchain document chunks
        '''
        doc_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        #split_docs = [doc_splitter.create_documents([document.page_content]) for document in documents]
        split_docs = doc_splitter.split_documents(documents)
        #split_docs = [doc for innerlist in split_docs for doc in innerlist]
        return split_docs
         
    def createRetriever(self, document_chunks, num_chunks_to_return):
        """
        Build embeddings + FAISS index, with thread caps for shared machines.
        """
        import os
        n = int(os.getenv("OMP_NUM_THREADS", "8"))  # uses your exported value if set
        # Limit PyTorch threads (embedding model uses torch under the hood)
        os.environ["OMP_NUM_THREADS"] = str(n)
        os.environ["OPENBLAS_NUM_THREADS"] = str(n)
        os.environ["MKL_NUM_THREADS"] = str(n)
        os.environ["VECLIB_MAXIMUM_THREADS"] = str(n)
        os.environ["NUMEXPR_NUM_THREADS"] = str(n)
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        
        try:
            import torch
            torch.set_num_threads(n)
            torch.set_num_interop_threads(1)
        except Exception:
            pass

        # Limit FAISS threads
        try:
            import faiss
            faiss.omp_set_num_threads(n)
        except Exception:
            pass

        model_name = "BAAI/bge-small-en-v1.5"
        self.huggingface_embeddings = HuggingFaceBgeEmbeddings(model_name=model_name)
        self.vector_store = FAISS.from_documents(document_chunks, embedding=self.huggingface_embeddings)

        return self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": num_chunks_to_return}
        )
        