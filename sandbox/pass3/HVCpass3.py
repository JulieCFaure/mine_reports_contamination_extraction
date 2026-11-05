import os, json, pickle
import numpy as np
from dotenv import load_dotenv
import importlib
import dspy
import re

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
search_kwargs=3000 # edit as needed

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
# pass 3c - fraction of contaminant in waste rock
#p3c_queries = {'Molybdenum': "molybdenum in waste rock", 'Copper': "copper in waste rock", 'Sulphur': "sulphur, sulphide, or sulphate in waste rock", 'Iron': "iron in waste rock"} # input

# p3c_queries = {
#   "Copper":    "waste rock geochemistry copper concentration mg/kg ppm percent",
#   "Molybdenum":"waste rock geochemistry molybdenum concentration mg/kg ppm percent",
#   "Iron":      "waste rock geochemistry iron concentration mg/kg ppm percent",
#   "Selenium":  "waste rock geochemistry selenium concentration mg/kg ppm",
#   "Chromium":  "waste rock geochemistry chromium concentration mg/kg ppm",
#   "Uranium":   "waste rock geochemistry uranium concentration mg/kg ppm",
#   "Aluminum":  "waste rock geochemistry aluminium aluminum concentration mg/kg ppm percent",
#   "Sulphate":  "waste rock total sulfur sulphur sulfide sulfate sulphate percent concentration",
#   "Manganese": "waste rock geochemistry manganese concentration mg/kg ppm",
#   "Mercury":   "waste rock geochemistry mercury concentration mg/kg ppm",
#   "Cadmium":   "waste rock geochemistry cadmium concentration mg/kg ppm",
#   "Zinc":      "waste rock geochemistry zinc concentration mg/kg ppm",
#   "Arsenic":   "waste rock geochemistry arsenic concentration mg/kg ppm",
# }

## this query is too focused on haveing PAG, ARD, etc. and theefore on seepage or qualitative description of the mobilization of teh contaminant rather than the concentration in waster rock 
# p3c_queries = {
#   "Copper":    "copper OR Cu AND (waste rock OR production waste rock OR overburden OR blast hole OR 'blast hole chips' OR PAG OR ARD OR ABA) AND (concentration OR content OR assay OR geochem* OR ppm OR 'mg/kg' OR '%') -seepage -porewater -effluent",
#   "Molybdenum":"molybdenum OR Mo AND (waste rock OR production waste rock OR overburden OR blast hole OR 'blast hole chips' OR PAG OR ARD OR ABA) AND (concentration OR content OR assay OR geochem* OR ppm OR 'mg/kg' OR '%') -seepage -porewater -effluent",
#   "Iron":      "iron OR Fe AND (waste rock OR production waste rock OR overburden OR blast hole OR 'blast hole chips' OR PAG OR ARD OR ABA) AND (concentration OR content OR assay OR geochem* OR ppm OR 'mg/kg' OR '%') -seepage -porewater -effluent",
#   "Selenium":  "selenium OR Se AND (waste rock OR production waste rock OR overburden OR blast hole OR 'blast hole chips' OR PAG OR ARD OR ABA) AND (concentration OR content OR assay OR geochem* OR ppm OR 'mg/kg') -seepage -porewater -effluent",
#   "Chromium":  "chromium OR Cr AND (waste rock OR production waste rock OR overburden OR blast hole OR 'blast hole chips' OR PAG OR ARD OR ABA) AND (concentration OR content OR assay OR geochem* OR ppm OR 'mg/kg') -seepage -porewater -effluent",
#   "Uranium":   "uranium OR U AND (waste rock OR production waste rock OR overburden OR blast hole OR 'blast hole chips' OR PAG OR ARD OR ABA) AND (concentration OR content OR assay OR geochem* OR ppm OR 'mg/kg') -seepage -porewater -effluent",
#   "Aluminum":  "aluminum OR aluminium OR Al AND (waste rock OR production waste rock OR overburden OR blast hole OR 'blast hole chips' OR PAG OR ARD OR ABA) AND (concentration OR content OR assay OR geochem* OR ppm OR 'mg/kg' OR '%') -seepage -porewater -effluent",
#   "Sulphate":  "(sulphate OR sulfate OR 'sulphate-sulphur' OR 'sulfate-sulfur' OR sulphur OR sulfur OR sulphide OR sulfide) AND (waste rock OR production waste rock OR overburden OR blast hole OR 'blast hole chips' OR ABA OR ARD OR PAG) AND ('total sulphur' OR 'sulphide-sulphur' OR 'sulphate' OR 'sulfate' OR 'sulfur occurrence' OR concentration OR '%') -seepage -porewater -effluent",
#   "Manganese": "manganese OR Mn AND (waste rock OR production waste rock OR overburden OR blast hole OR 'blast hole chips' OR PAG OR ARD OR ABA) AND (concentration OR content OR assay OR geochem* OR ppm OR 'mg/kg') -seepage -porewater -effluent",
#   "Mercury":   "mercury OR Hg AND (waste rock OR production waste rock OR overburden OR blast hole OR 'blast hole chips' OR PAG OR ARD OR ABA) AND (concentration OR content OR assay OR geochem* OR ppm OR 'mg/kg') -seepage -porewater -effluent",
#   "Cadmium":   "cadmium OR Cd AND (waste rock OR production waste rock OR overburden OR blast hole OR 'blast hole chips' OR PAG OR ARD OR ABA) AND (concentration OR content OR assay OR geochem* OR ppm OR 'mg/kg') -seepage -porewater -effluent",
#   "Zinc":      "zinc OR Zn AND (waste rock OR production waste rock OR overburden OR blast hole OR 'blast hole chips' OR PAG OR ARD OR ABA) AND (concentration OR content OR assay OR geochem* OR ppm OR 'mg/kg') -seepage -porewater -effluent",
#   "Arsenic":   "arsenic OR As AND (waste rock OR production waste rock OR overburden OR blast hole OR 'blast hole chips' OR PAG OR ARD OR ABA) AND (concentration OR content OR assay OR geochem* OR ppm OR 'mg/kg') -seepage -porewater -effluent",
# }

### another trial specific query but without teh "PAG ORD ARD" etc.
# BASE_WR = (
#     '({TERM}) AND '
#     '("waste rock" OR overburden OR "production waste rock" OR dump* OR stockpile* OR '
#     '"blast hole" OR "blast hole chips" OR "rock type" OR litholog* OR "geochemical analysis") AND '
#     '(assay OR "whole rock" OR "whole-rock" OR "solid phase" OR "solid-phase" OR '
#     '"rock chemistry" OR geochem* OR elemental OR "trace element*" OR "multi-element" OR '
#     'ICP OR XRF OR "mg/kg" OR ppm OR "%" OR "wt%" OR "g/t") AND '
#     '(table OR appendix OR summary OR composite OR sample*) AND '
#     '-(seep* OR seepage OR porewater OR "pore water" OR effluent OR leachat* OR barrel OR '
#     'drainage OR dissolved OR aqueous OR runoff OR "water quality")'
# )

# def wr_query(term):
#     return BASE_WR.format(TERM=term)

# p3c_queries = {
#     "Copper":      wr_query("copper OR Cu"),
#     "Molybdenum":  wr_query("molybdenum OR Mo"),
#     "Iron":        wr_query("iron OR Fe"),
#     "Selenium":    wr_query("selenium OR Se"),
#     "Chromium":    wr_query("chromium OR Cr OR 'hexavalent chromium' OR Cr(VI)"),
#     "Uranium":     wr_query("uranium OR U"),
#     "Aluminum":    wr_query("aluminum OR aluminium OR Al"),
#     "Manganese":   wr_query("manganese OR Mn"),
#     "Mercury":     wr_query("mercury OR Hg"),
#     "Cadmium":     wr_query("cadmium OR Cd"),
#     "Zinc":        wr_query("zinc OR Zn"),
#     "Arsenic":     wr_query("arsenic OR As"),

#     # Sulphur is special: target solid-phase sulphur forms used in ABA/ARD rock characterization
#     "Sulphur": (
#         '(("total sulfur" OR "total sulphur" OR "sulphide sulfur" OR "sulfide sulfur" OR '
#         '"sulphate sulfur" OR "sulfate sulfur" OR sulphide OR sulfide OR sulphur OR sulfur) AND '
#         '("waste rock" OR overburden OR "production waste rock" OR dump* OR stockpile* OR '
#         '"blast hole" OR "blast hole chips") AND '
#         '(assay OR "geochemical analysis" OR ABA OR "acid base accounting" OR '
#         '"mg/kg" OR ppm OR "%" OR "wt%") AND '
#         '(table OR appendix OR summary OR composite OR sample*) AND '
#         '-(seep* OR seepage OR porewater OR "pore water" OR effluent OR leachat* OR '
#         'dissolved OR aqueous OR runoff OR "water quality"))'
#     )
# }

# p3c_queries = {
#   "Copper":    "copper concentration in waste rock geochemistry",
#   "Molybdenum":"molybdenum concentration in waste rock geochemistry",
#   "Iron":      "iron concentration in waste rock geochemistry",
#   "Selenium":  "selenium concentration in waste rock geochemistry",
#   "Chromium":  "chromium concentration in waste rock geochemistry",
#   "Uranium":   "uranium concentration in waste rock geochemistry",
#   "Aluminum":  "aluminum concentration in waste rock geochemistry",
#   "Sulphate":  "sulphur, sulfide or sulphate concentration in waste rock geochemistry",
#   "Manganese": "manganese concentration in waste rock geochemistry",
#   "Mercury":   "mercury concentration in waste rock geochemistry",
#   "Cadmium":   "cadmium concentration in waste rock geochemistry",
#   "Zinc":      "zinc concentration in waste rock geochemistry",
#   "Arsenic":   "arsenic concentration in waste rock geochemistry",
# }

p3c_queries = {
  "Copper":    "copper in waste rock",
  "Molybdenum":"molybdenum in waste rock",
  "Iron":      "iron in waste rock",
  "Selenium":  "selenium in waste rock",
  "Chromium":  "chromium in waste rock",
  "Uranium":   "uranium in waste rock",
  "Aluminum":  "aluminum in waste rock",
  "Sulphate":  "sulphur OR sulfide OR sulphate in waste rock",
  "Manganese": "manganese in waste rock",
  "Mercury":   "mercury in waste rock",
  "Cadmium":   "cadmium in waste rock",
  "Zinc":      "zinc in waste rock",
  "Arsenic":   "arsenic in waste rock",
}

# notes from chat with Andreas
# make contingency matrix and see if they both agree or not. swap model with a differetn model, but a similar one - say they agree with with other (%?). or use a big model to assess the other model. 
# if w want to inlcude more mines, do the testing on several mines
# if i check manually anyways. check manually for a contaminant (e.g., Selenium) - select some chunks with the word selenium, and see if the LM detects stuff that it needs to detect. do careful test for one substance, make it thorough. Give some numbers to compare human performance and LM performance (how many I founc or miss vs how many the machine finds)
# maybe give to Kyle's student instructions and give the PDF(s) to find info & see if it's more succesful. Write a small instruction to give the people (instruciton + PDF being the output)
# with limited resources, it's a good priortity to start with XX

# pass 3d - ore grade 
p3d_queries = {'Molybdenum': "molybdenum ore grade OR molybdenum mill head grade", 'Copper': "copper ore grade OR copper mill head grade"} # input

# pass 3e - fraction of contaminants in tailings materials
p3e_queries = {'Sulphur': "sulphur, sulphide, or sulphate in tailings", 'Iron': "iron in tailings"}

p3e_queries = {
  "Copper":    "copper in tailings",
  "Molybdenum":"molybdenum in tailings",
  "Iron":      "iron in tailings",
  "Selenium":  "selenium in tailings",
  "Chromium":  "chromium in tailings",
  "Uranium":   "uranium in tailings",
  "Aluminum":  "aluminum in tailings",
  "Sulphate":  "sulphur OR sulfide OR sulphate in tailings",
  "Manganese": "manganese in tailings",
  "Mercury":   "mercury in tailings",
  "Cadmium":   "cadmium in tailings",
  "Zinc":      "zinc in tailings",
  "Arsenic":   "arsenic in tailings",
}

############################## 6- Retrieve chunks
# pass_3c_retrieved_chunks = {}
# for contaminant, query in p3c_queries.items():
#     docs_raw = retriever_hvcc_all.invoke(query)
#     pass_3c_retrieved_chunks[contaminant] = dedupe_docs(docs_raw)[:100] # 3000 is input
 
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

# pass_3d_retrieved_chunks = {}
# for contaminant, query in p3d_queries.items():
#     docs_raw = retriever_hvcc_all.invoke(query)
#     pass_3d_retrieved_chunks[contaminant] = dedupe_docs(docs_raw)[:3000]  # 3000 input. we can keep all without filtering here because we have only 2 contaminants to assess

# pass_3e_retrieved_chunks = {}
# for contaminant, query in p3e_queries.items():
#     docs_raw = retriever_hvcc_all.invoke(query)
#     pass_3e_retrieved_chunks[contaminant] = dedupe_docs(docs_raw)[:10]  # 3000 input

pass_3e_retrieved_chunks = {}
for contaminant, query in p3e_queries.items():
    docs_raw = retriever_hvcc_all.invoke(query)
    docs_deduped = dedupe_docs(docs_raw) 
    pass_3e_retrieved_chunks[contaminant] = filter_docs_units_ratios(docs_deduped)

######################## 7 - Get and save dfs

OUT_DIR = "./outputs"
os.makedirs(OUT_DIR, exist_ok=True)
p3c_DIR = os.path.join(OUT_DIR, "pass3c"); os.makedirs(p3c_DIR, exist_ok=True)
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
# pass_3d_dfs = {}
# for contaminant, chunks in pass_3d_retrieved_chunks.items():
#     f_ore_df = run_ore_grade_extraction(contaminant=contaminant, docs=chunks, prog=prog_3d, require_presence=False)
#     pass_3d_dfs[contaminant] = f_ore_df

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


##################################### 8 - Notes for anthropogenic contaminants and other contaminants

# N species (nitrate, nitrite, and ammonia) come mostly from explosive residues - so we need to quantify that. can also come from processing additives 
# oxygen also found in first pass- usually in water in tailings, so we might not need to quantify this 

