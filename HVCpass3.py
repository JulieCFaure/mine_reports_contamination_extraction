import os, random
import numpy as np
import pickle
from dotenv import load_dotenv
import dspy
import importlib
import Small_helper_functions as shf
importlib.reload(shf)
from Small_helper_functions import (
    dedupe_docs, loads_array_robust, make_process_df_second_pass,
    run_wr_extraction, run_ore_grade_extraction
)
from build_retriever import build_retriever
from Small_helper_functions import dedupe_docs, loads_array_robust, make_process_df_second_pass, run_wr_extraction, run_ore_grade_extraction, run_tailings_extraction
from collections import defaultdict
by_source = defaultdict(list)
import pandas as pd
import re
from build_retriever import GradioLLMWrapper
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
import pickle
SEED = 42
np.random.seed(SEED)
import importlib
from evidence_check import evidence_matches  
from DSPySignatures import WasteRockMetal, OreGradeMetal, TailingsMetal


load_dotenv()

################# 1- Set max threads
N = int(os.getenv("OMP_NUM_THREADS", "16"))  # pick default you like

# BLAS / OpenMP / NumExpr thread caps
os.environ["OMP_NUM_THREADS"] = str(N)
os.environ["OPENBLAS_NUM_THREADS"] = str(N)
os.environ["MKL_NUM_THREADS"] = str(N)
os.environ["VECLIB_MAXIMUM_THREADS"] = str(N)
os.environ["NUMEXPR_NUM_THREADS"] = str(N)

try:
    import torch
    torch.set_num_threads(N)
    torch.set_num_interop_threads(1)
except Exception:
    pass

import json

def jloads(s, default=None):
    try:
        return json.loads(s)
    except Exception:
        return default

# HuggingFace tokenizers often spawn threads unless disabled
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Optional: reduce OpenMP oversubscription
os.environ["KMP_BLOCKTIME"] = "0"

######################### 2- set up DSPy
key = os.environ["HUGGINGFACE_API_KEY"]

lm = dspy.LM(
    model="openai/openai/gpt-oss-120b:together",
    model_type="chat",
    temperature=0.0, # sets how much the model is confident (very confident - play with this hyperparameter, also in the ollama versio)
    max_tokens=2500,            # start small for stability; raise later if needed
    api_base="https://router.huggingface.co/v1",
    api_key=key,
)

dspy.configure(lm=lm, cache=True)


############################ 3- Import retriever
search_kwargs=3500 # edit as needed

emb = HuggingFaceBgeEmbeddings(model_name="BAAI/bge-small-en-v1.5")

INDEX_DIR = "./faiss_hvc_all_index"
vs = FAISS.load_local(INDEX_DIR, emb, allow_dangerous_deserialization=True)
retriever_hvcc_all = vs.as_retriever(search_type="similarity", search_kwargs={"k": search_kwargs})

failed_pdfs = json.load(open(os.path.join(INDEX_DIR, "failed_pdfs.json"))) if os.path.exists(os.path.join(INDEX_DIR, "failed_pdfs.json")) else []

################################# 4- Prepare dspy with siganture: independently from the specific contaminant, we can prepare prog_3c and prog_3d
prog_3c = dspy.Predict(WasteRockMetal)
prog_3d = dspy.Predict(OreGradeMetal)
prog_3e = dspy.Predict(TailingsMetal)

#############################3 5- Set up the queries 
# pass 3c - fraction of contaminant in waste rock
p3c_queries = {'Molybdenum': "molybdenum in waste rock", 'Copper': "copper in waste rock", 'Sulphur': "sulphur, sulphide, or sulphate in waste rock", 'Iron': "iron in waste rock"} # input

# pass 3d - ore grade 
p3d_queries = {'Molybdenum': "molybdenum ore grade OR molybdenum mill head grade", 'Copper': "copper ore grade OR copper mill head grade"} # input

# pass 3e - fraction of contaminants in tailings materials
p3e_queries = {'Sulphur': "sulphur, sulphide, or sulphate in tailings", 'Iron': "iron in tailings"}

############################## 6- Retrieve chunks
pass_3c_retrieved_chunks = {}
for contaminant, query in p3c_queries.items():
    docs_raw = retriever_hvcc_all.invoke(query)
    pass_3c_retrieved_chunks[contaminant] = dedupe_docs(docs_raw)[:3000] # 3000 is input
 
pass_3d_retrieved_chunks = {}
for contaminant, query in p3d_queries.items():
    docs_raw = retriever_hvcc_all.invoke(query)
    pass_3d_retrieved_chunks[contaminant] = dedupe_docs(docs_raw)[:3000]  # 3000 input

pass_3e_retrieved_chunks = {}
for contaminant, query in p3e_queries.items():
    docs_raw = retriever_hvcc_all.invoke(query)
    pass_3e_retrieved_chunks[contaminant] = dedupe_docs(docs_raw)[:3000]  # 3000 input


######################## 7 - Get dfs
# pass 3c
pass_3c_dfs = {}
for contaminant, chunks in pass_3c_retrieved_chunks.items():
    f_wr_df = run_wr_extraction(contaminant=contaminant, docs=chunks, prog=prog_3c, require_presence=False)
    pass_3c_dfs[contaminant] = f_wr_df

# pass 3d
pass_3d_dfs = {}
for contaminant, chunks in pass_3d_retrieved_chunks.items():
    f_ore_df = run_ore_grade_extraction(contaminant=contaminant, docs=chunks, prog=prog_3d, require_presence=False)
    pass_3d_dfs[contaminant] = f_ore_df

# pass 3e
pass_3e_dfs = {}
for contaminant, chunks in pass_3e_retrieved_chunks.items():
    f_tail_df = run_tailings_extraction(contaminant=contaminant, docs=chunks, prog=prog_3e, require_presence=False)
    pass_3e_dfs[contaminant] = f_tail_df