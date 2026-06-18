import os, json, pickle
import numpy as np
from dotenv import load_dotenv
import importlib
import dspy
import re
import pandas as pd

import Small_helper_functions as shf
importlib.reload(shf)
from Small_helper_functions import (
    dedupe_docs, loads_array_robust, make_process_df_second_pass,
    run_wr_extraction, run_ore_grade_extraction, run_tailings_extraction
)

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from superseded.DSPySignatures import WasteRockMetal, OreGradeMetal, TailingsMetal

SEED = 42
np.random.seed(SEED)

load_dotenv()

# threads
N = int(os.getenv("OMP_NUM_THREADS", "16"))
os.environ["OMP_NUM_THREADS"] = str(N)
os.environ["OPENBLAS_NUM_THREADS"] = str(N)
os.environ["MKL_NUM_THREADS"] = str(N)
os.environ["VECLIB_MAXIMUM_THREADS"] = str(N)
os.environ["NUMEXPR_NUM_THREADS"] = str(N)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["KMP_BLOCKTIME"] = "0"


# HuggingFace tokenizers often spawn threads unless disabled
os.environ["TOKENIZERS_PARALLELISM"] = "false"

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
search_kwargs=6000 # edit as needed

emb = HuggingFaceBgeEmbeddings(model_name="BAAI/bge-small-en-v1.5")

INDEX_DIR = "./faiss_hvc_all_index"
vs = FAISS.load_local(INDEX_DIR, emb, allow_dangerous_deserialization=True)
retriever_hvcc_all = vs.as_retriever(search_type="similarity", search_kwargs={"k": search_kwargs})

failed_pdfs = json.load(open(os.path.join(INDEX_DIR, "failed_pdfs.json"))) if os.path.exists(os.path.join(INDEX_DIR, "failed_pdfs.json")) else []

################################# 4- Prepare dspy with siganture: independently from the specific contaminant, we can prepare prog_3c and prog_3d
prog_3c = dspy.Predict(WasteRockMetal)
prog_3d = dspy.Predict(OreGradeMetal)
prog_3e = dspy.Predict(TailingsMetal)

############################# 5- Set up the queries 

p3c_queries = {
  "Copper":    "waste rock composition",
  "Molybdenum":"waste rock composition",
  "Iron":      "waste rock composition",
  "Selenium":  "waste rock composition",
  "Chromium":  "waste rock composition",
  "Uranium":   "waste rock composition",
  "Aluminum":  "waste rock composition",
  "Sulphate":  "waste rock composition",
  "Manganese": "waste rock composition",
  "Mercury":   "waste rock composition",
  "Cadmium":   "waste rock composition",
  "Zinc":      "waste rock composition",
  "Arsenic":   "waste rock composition",
}  # can customize for each contaminant as needed

# notes from chat with Andreas
# make contingency matrix and see if they both agree or not. swap model with a differetn model, but a similar one - say they agree with with other (%?). or use a big model to assess the other model. 
# if w want to inlcude more mines, do the testing on several mines
# if i check manually anyways. check manually for a contaminant (e.g., Selenium) - select some chunks with the word selenium, and see if the LM detects stuff that it needs to detect. do careful test for one substance, make it thorough. Give some numbers to compare human performance and LM performance (how many I founc or miss vs how many the machine finds)
# maybe give to Kyle's student instructions and give the PDF(s) to find info & see if it's more succesful. Write a small instruction to give the people (instruciton + PDF being the output)
# with limited resources, it's a good priortity to start with XX

# pass 3d - ore grade 
p3d_queries = {'Molybdenum': "molybdenum ore grade OR molybdenum mill head grade", 'Copper': "copper ore grade OR copper mill head grade"} # input

# pass 3e - fraction of contaminants in tailings materials

p3e_queries = {
  "Copper":    "tailings composition or contaminant measurements in tailings",
  "Molybdenum": "tailings composition or contaminant measurements in tailings",
  "Iron":      "tailings composition or contaminant measurements in tailings",
  "Selenium":  "tailings composition or contaminant measurements in tailings",
  "Chromium":  "tailings composition or contaminant measurements in tailings",
  "Uranium":   "tailings composition or contaminant measurements in tailings",
  "Aluminum":  "tailings composition or contaminant measurements in tailings",
  "Sulphate":  "tailings composition or contaminant measurements in tailings",
  "Manganese": "tailings composition or contaminant measurements in tailings",
  "Mercury":   "tailings composition or contaminant measurements in tailings",
  "Cadmium":   "tailings composition or contaminant measurements in tailings",
  "Zinc":      "tailings composition or contaminant measurements in tailings",
  "Arsenic":   "tailings composition or contaminant measurements in tailings",
} # can customize for each contaminant as needed

############################## 6- Retrieve chunks
 
# test: remove all chunks that don't have some type of unit in them
UNIT = re.compile(r"(?i)\b(mg/l|ug/l|µg/l|g/l|mg/kg|ug/g|µg/g|g/kg|g/t|mg/t|ppm|ppb|%|percent|wt%|wt\.%|ms/cm|us/cm|µs/cm|meq/l|mmol/l|mol/l|tss|tds)\b") # here we include more of the liquid phase units
RATIO = re.compile(r"\b\d+(?:\.\d+)?\s*:\s*\d+(?:\.\d+)?\b")  #we also want to be able to see if there is some unitless ratio

def filter_docs_units_ratios(docs):
    out = []
    for d in docs:
        t = d.page_content or ""
        if UNIT.search(t) or RATIO.search(t):
            out.append(d)
    return out

pass_3c_retrieved_chunks = {}
for contaminant, query in p3c_queries.items():
    docs_raw = retriever_hvcc_all.invoke(query)
    docs_deduped = dedupe_docs(docs_raw) 
    pass_3c_retrieved_chunks[contaminant] = filter_docs_units_ratios(docs_deduped)

pass_3d_retrieved_chunks = {}
for contaminant, query in p3d_queries.items():
    docs_raw = retriever_hvcc_all.invoke(query)
    pass_3d_retrieved_chunks[contaminant] = dedupe_docs(docs_raw)  # we can keep all without filtering here because we have only 2 contaminants to assess


pass_3e_retrieved_chunks = {}
for contaminant, query in p3e_queries.items():
    docs_raw = retriever_hvcc_all.invoke(query)
    docs_deduped = dedupe_docs(docs_raw) 
    pass_3e_retrieved_chunks[contaminant] = filter_docs_units_ratios(docs_deduped)

######################## 7 - Get and save dfs

OUT_DIR = "./outputs"
os.makedirs(OUT_DIR, exist_ok=True)
p3c_DIR = os.path.join(OUT_DIR, "pass3c"); os.makedirs(p3c_DIR, exist_ok=True)
p3d_DIR = os.path.join(OUT_DIR, "pass2d"); os.makedirs(p3d_DIR, exist_ok=True)
p3e_DIR = os.path.join(OUT_DIR, "pass3e"); os.makedirs(p3e_DIR, exist_ok=True)

# pass 3c
pass_3c_dfs = {}
for contaminant, chunks in pass_3c_retrieved_chunks.items():
    f_wr_df = run_wr_extraction(contaminant=contaminant, docs=chunks, prog=prog_3c, require_presence=False)
    pass_3c_dfs[contaminant] = f_wr_df

    csv_path = os.path.join(p3c_DIR, f"pass3c_{contaminant}.csv")
    f_wr_df.to_csv(csv_path, index=False)
    print(f"Saved {contaminant}: {csv_path} (rows={len(f_wr_df)})", flush=True)    

# # pass 3d
pass_3d_dfs = {}
for contaminant, chunks in pass_3d_retrieved_chunks.items():
    f_ore_df = run_ore_grade_extraction(contaminant=contaminant, docs=chunks, prog=prog_3d, require_presence=False)
    pass_3d_dfs[contaminant] = f_ore_df

    csv_path = os.path.join(p3d_DIR, f"pass3d_{contaminant}.csv")
    f_ore_df.to_csv(csv_path, index=False)
    print(f"Saved {contaminant}: {csv_path} (rows={len(f_ore_df)})", flush=True)

# pass 3e
pass_3e_dfs = {}
for contaminant, chunks in pass_3e_retrieved_chunks.items():
    f_tail_df = run_tailings_extraction(contaminant=contaminant, docs=chunks, prog=prog_3e, require_presence=False)
    pass_3e_dfs[contaminant] = f_tail_df

    csv_path = os.path.join(p3e_DIR, f"pass3e_{contaminant}.csv")
    f_tail_df.to_csv(csv_path, index=False)
    print(f"Saved {contaminant}: {csv_path} (rows={len(f_tail_df)})", flush=True)



########### save outputs as pkl


with open(os.path.join(OUT_DIR, "pass_3c_dfs.pkl"), "wb") as f:
    pickle.dump(pass_3c_dfs, f, protocol=pickle.HIGHEST_PROTOCOL)

with open(os.path.join(OUT_DIR, "pass_3e_dfs.pkl"), "wb") as f:
    pickle.dump(pass_3e_dfs, f, protocol=pickle.HIGHEST_PROTOCOL)


########## save outputs as csvs in one single csv 
pd.concat(pass_3c_dfs, names=["query_contaminant"]).reset_index(level=0).to_csv(
    "./outputs/pass3c_all_lines.csv",
    index=False
)

pd.concat(pass_3e_dfs, names=["query_contaminant"]).reset_index(level=0).to_csv(
    "./outputs/pass3e_all_lines.csv",
    index=False
)


##################################### 8 - Notes for anthropogenic contaminants and other contaminants

# N species (nitrate, nitrite, and ammonia) come mostly from explosive residues - so we need to quantify that. can also come from processing additives 
# oxygen also found in first pass- usually in water in tailings, so we might not need to quantify this 

