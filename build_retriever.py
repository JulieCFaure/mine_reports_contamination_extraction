import os
from dotenv import load_dotenv
from typing import Any
from langchain_community.llms import Ollama
from langchain_openai import OpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import RetrievalQA
from langchain_core.language_models import BaseLLM
from langchain_core.runnables import Runnable
from gradio_client import Client
from pydantic import PrivateAttr
from langchain_core.outputs import Generation, LLMResult
from retriever import Retriever

def get_llm_port():
    """
    Read the LLM port from 'llm_port.txt' and returns the port number, or None if the file is missing.
    """
    try:
        with open("llm_port.txt", "r") as f:
            return f.read().strip()
    except FileNotFoundError:
        print("Error: 'llm_port.txt' not found. Ensure the LLM is running.")
        return None

class GradioLLMWrapper(BaseLLM, Runnable):
    # NOTE : This class is given and does not have to be implemented or changed.
    _client: Any = PrivateAttr()

    def __init__(self, space_name: str, hf_token: str):
        super().__init__()
        object.__setattr__(
            self,
            "_client",
            Client(space_name, token=hf_token, httpx_kwargs={"timeout": 180})
        )

    def _call(self, prompt: str, **kwargs: Any) -> str:
        result = object.__getattribute__(self, "_client").predict(prompt)
        return result

    def invoke(self, input: str, **kwargs: Any) -> str:
        return self._call(input, **kwargs)

    def _generate(self, prompts: list[str], **kwargs: Any) -> list[str]:
        return [self._call(prompt, **kwargs) for prompt in prompts]

    def generate(self, prompts: list[str], **kwargs: Any) -> LLMResult:
        generations = self._generate(prompts, **kwargs)
        return LLMResult(
            generations=[[Generation(text=gen)] for gen in generations]
        )

    @property
    def _llm_type(self) -> str:
        return "gradio-flan"

class build_retriever:
    def __init__(self, data_dir, llm_type="ollama_only", init_retriever=True, llm_model="llama3.2", llm_ag=None, chunk_size=2000, chunk_overlap=50, num_chunks_to_return=10, skip_first_pages=0, top_frac=0.0, bottom_frac=0.0): 
        '''
        Initializes the RAG chain by selecting an LLM backend and loading the document retriever system.
        Load the api-key & space name from the .env file and initialize self.llm and self.retriever_system
        You will need to get an API Access Token to access the HuggingFace models. See notebook
        instructions in section 7.2.0 for more information on obtaining an API Access Token, space name, and setting up 
        a .env file to store the token. DO NOT upload your API token to Gradescope.

        Args:
            data_dir: String path of folder location of PDFs to load
            llm_ag: Custom LLM agent for injecting a pre-initialized model manually.
            llm_type: String to determine which llm to use (for Q8)
            init_retriever: boolean switch on whether to instantiate retriever (for Q8)
            llm_model: String specifiying which ollama model to use (for Q8)

        Initialize:
            self.llm: LLM from HuggingFaceHub. 
            self.retriever_system: your implemented retrieval system from retriever.py

        Returns:
            None

        NOTE : This function is given and does not have to be implemented.
        '''

        self.chunk_size= chunk_size
        self.chunk_overlap=chunk_overlap
        self.num_chunks_to_return=num_chunks_to_return
        self.skip_first_pages=skip_first_pages
        self.top_frac=top_frac
        self.bottom_frac=bottom_frac

        if llm_ag is not None:
            self.llm = llm_ag

        elif llm_type == "ollama_only":
            self.set_ollama_only(llm_model=llm_model)

        elif llm_type == "gradio_flan":
            load_dotenv()
            api_key = os.getenv("HUGGINGFACE_API_KEY")
            space_name = os.getenv("GRADIO_SPACE_NAME")
            self.llm = GradioLLMWrapper(
                space_name=space_name,
                hf_token=api_key
            )


        # load the retriever system - do not change
        if init_retriever:
            self.retriever_system = self.init_retriever_system(data_dir)

    def set_ollama_only(self, llm_model="llama3.2"):
        '''
        Q8: Initialize self.llm using Ollama and set model to the llm_model

        Args:
            llm_model: String specifiying which ollama model to use

        Initialize:
            self.llm: llm_model from ollama

        Returns:
            None
        Hint: See the Jupyter Notebook for documentation on the imported Ollama wrapper
        '''
        self.llm = Ollama(model=llm_model)


    def init_retriever_system(self, data_dir):
        '''
        Initialize your retriever system by instantiating your retriever implementation from retriever.py and loading the documents in the PDF directory.
        Split the loaded documents into chunks and use the chunks to create and return the VectorStoreRetriever

        Args:
            data_dir: String path of folder location of PDFs to load

        Returns:
            retriever: langchain VectorStoreRetriever

        HINT: You can refer to the local test code in 7.1.3 to see an example of how we initialize a retriever.
        You may omit chunk_size, chunk_overlap, and num_chunks_to_return to use their default values.
        '''
        stu_retriever = Retriever()
        output_documents, failed_pdfs = stu_retriever.loadDocuments(data_dir=data_dir, skip_first_pages=self.skip_first_pages, top_frac=self.top_frac, bottom_frac=self.bottom_frac)
        self.failed_pdfs = failed_pdfs
        output_chunks = stu_retriever.splitDocuments(documents=output_documents, chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap)
        vsretriever = stu_retriever.createRetriever(document_chunks=output_chunks, num_chunks_to_return=self.num_chunks_to_return)
        return vsretriever
