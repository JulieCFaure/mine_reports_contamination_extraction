# to run in the terminal: 
# cd ~/GWF_NLP_Code
# nohup /home/EAWAG/faurejul/.conda/envs/GWF_NLP/bin/python HVCpass2.py \
#   > outputs/pass2_run_$(date +%Y%m%d_%H%M%S).log 2>&1 &


import random, os, json, pickle
import numpy as np
from dotenv import load_dotenv
import importlib
import dspy

import Small_helper_functions as shf
importlib.reload(shf)
from Small_helper_functions import (
    dedupe_docs, make_process_df_second_pass
)

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceBgeEmbeddings

from superseded.DSPySignatures import ContaminantProcessAsso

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
    temperature=0.0,
    max_tokens=2500,
    api_base="https://router.huggingface.co/v1",
    api_key=key,
)

dspy.configure(lm=lm, cache=True)

proc_prog = dspy.Predict(ContaminantProcessAsso)


############################ 3- Import retriever
search_kwargs = 3500  # edit as needed

emb = HuggingFaceBgeEmbeddings(model_name="BAAI/bge-small-en-v1.5")

INDEX_DIR = "./faiss_hvc_all_index"
vs = FAISS.load_local(INDEX_DIR, emb, allow_dangerous_deserialization=True)
retriever_hvcc_all = vs.as_retriever(search_type="similarity", search_kwargs={"k": search_kwargs})

failed_pdfs = json.load(open(os.path.join(INDEX_DIR, "failed_pdfs.json"))) if os.path.exists(os.path.join(INDEX_DIR, "failed_pdfs.json")) else []

############################# 4- Set up the queries (Pass 2)
# p2_queries = {
#   # "Copper":    "mentions of copper as a contaminant",  # uncomment if we also want contaminants mined 
#   # "Molybdenum":"mentions of molybdenum as a contaminant", # uncomment if we also want contaminant mined
#   "Iron":      "mentions of iron", # using "mentions of iron" is effectively the same as "iron" but doesn't make the retrieval worse
#   "Selenium":  "mentions of selenium",
#   "Chromium":  "mentions of chromium",
#   "Uranium":   "mentions of uranium",
#   "Aluminum":  "mentions of aluminum OR aluminium",
#   "Sulphate":  "mentions of Sulphate or Sulphide or Sulphur",
#   "Manganese": "mentions of manganese",
#   "Mercury":   "mentions of mercury",
#   "Cadmium":   "mentions of cadmium",
#   "Zinc":      "mentions of zinc",
#   "Arsenic":   "mentions of arsenic",
# }

p2_queries = {
  # "Copper":    "mentions of copper as a contaminant",  # uncomment if we also want contaminants mined 
  # "Molybdenum":"mentions of molybdenum as a contaminant", # uncomment if we also want contaminant mined
  "Iron":      "iron contamination", # using "mentions of iron" is effectively the same as "iron" but doesn't make the retrieval worse
  "Selenium":  "selenium contamination",
  "Chromium":  "chromium contamination",
  "Uranium":   "uranium contamination",
  "Aluminum":  "aluminum OR aluminium contamination",
  "Sulphate":  "Sulphate or Sulphide or Sulphur contamination",
  "Manganese": "manganese contamination",
  "Mercury":   "mercury contamination",
  "Cadmium":   "cadmium contamination",
  "Zinc":      "zinc contamination",
  "Arsenic":   "arsenic contamination",
}

p2_max_chunks = {  # cut the top n chunks, depending on the contaminaant. seems fair to keep 3000 for the minerals mined but it's too high for the other contaminants
  # "Copper":    3000,
  # "Molybdenum":3000,
  "Iron":      1000,
  "Selenium":  1000,
  "Chromium":  1000,
  "Uranium":   1000,
  "Aluminum":  1000,
  "Sulphate":  1000,
  "Manganese": 1000,
  "Mercury":   1000,
  "Cadmium":   1000,
  "Zinc":      1000,
  "Arsenic":   1000,
}

############################## 6- Retrieve chunks
pass_2_retrieved_chunks = {}
for contaminant, query in p2_queries.items():
    print("\n==============================", flush=True)
    print("LOOP contaminant =", repr(contaminant), flush=True)
    print("QUERY =", repr(query), flush=True)

    docs_raw = retriever_hvcc_all.invoke(query)
    pass_2_retrieved_chunks[contaminant] = dedupe_docs(docs_raw)[:p2_max_chunks[contaminant]]

    print(f"{contaminant}: retrieved={len(docs_raw)} deduped={len(pass_2_retrieved_chunks[contaminant])}", flush=True)

# # to save the retrieved chunks for a contaminant
# os.makedirs("./outputs", exist_ok=True)
# with open("./outputs/zinc_chunks.txt", "w", encoding="utf-8") as f:
#     f.write("\n\n==== CHUNK ====\n\n".join([d.page_content for d in pass_2_retrieved_chunks["Zinc"]]))
# print("Saved ./outputs/zinc_chunks.txt", flush=True)

# ########################### 6 bis - Save Training, validation, and testin sets -- keep as comment ########
OUT = "./outputs/labelstudio"
os.makedirs(OUT, exist_ok=True)

tasks = []
for contaminant, docs in pass_2_retrieved_chunks.items():
    idxs = random.sample(range(len(docs)), min(20, len(docs)))
    for idx in idxs:
        d = docs[idx]
        md = d.metadata or {}
        source = md.get("source", "")
        page   = md.get("page", "")
        year   = md.get("year", "")
        pdf_name = os.path.basename(source) if source else ""

        tasks.append({"data": {
            "text": d.page_content,
            "pdf_name": pdf_name,
            "contaminant": contaminant,
            "chunk_id": idx,
            "source": source,
            "page": page,
            "year": year
        }})

with open(os.path.join(OUT, "20_each_contaminant.json"), "w", encoding="utf-8") as f:
    json.dump(tasks, f, ensure_ascii=False, indent=2)

# ######################## 7 - Get and save dfs
# OUT_DIR = "./outputs"
# os.makedirs(OUT_DIR, exist_ok=True)
# p2_DIR = os.path.join(OUT_DIR, "pass2"); os.makedirs(p2_DIR, exist_ok=True)

# pass_2_dfs = {}

# for contaminant, chunks in pass_2_retrieved_chunks.items():
#     contaminant_for_prompt = contaminant
#     if contaminant == "Sulphate":
#         contaminant_for_prompt = "sulphur in any form, including sulphate and sulphide"

#     p2_df = make_process_df_second_pass(chunks, proc_prog, contaminant=contaminant_for_prompt)
#     pass_2_dfs[contaminant] = p2_df

#     csv_path = os.path.join(p2_DIR, f"pass2_{contaminant}.csv")
#     p2_df.to_csv(csv_path, index=False)
#     print(f"Saved {contaminant}: {csv_path} (rows={len(p2_df)})", flush=True)


# ########### save outputs as pkl
# with open(os.path.join(OUT_DIR, "pass_2_dfs.pkl"), "wb") as f:
#     pickle.dump(pass_2_dfs, f, protocol=pickle.HIGHEST_PROTOCOL)

# print(f"Saved dict PKL: {os.path.join(OUT_DIR, 'pass_2_dfs.pkl')}", flush=True)

# ######################## 7 - Get and save dfs
# OUT_DIR = "./outputs"
# os.makedirs(OUT_DIR, exist_ok=True)
# p2_DIR = os.path.join(OUT_DIR, "pass2"); os.makedirs(p2_DIR, exist_ok=True)

# pass_2_process_dfs = {}
# pass_2_chunks_dfs  = {}

# for contaminant, chunks in pass_2_retrieved_chunks.items():
#     contaminant_for_prompt = contaminant
#     if contaminant == "Sulphate":
#         contaminant_for_prompt = "sulphur in any form, including sulphate and sulphide"

#     p2_process_df, p2_chunks_df = make_process_df_second_pass(
#         chunks, proc_prog, contaminant=contaminant_for_prompt
#     )

#     pass_2_process_dfs[contaminant] = p2_process_df
#     pass_2_chunks_dfs[contaminant]  = p2_chunks_df

#     # save both csvs
#     csv_path_proc = os.path.join(p2_DIR, f"pass2_process_{contaminant}.csv")
#     p2_process_df.to_csv(csv_path_proc, index=False)
#     print(f"Saved {contaminant} process_df: {csv_path_proc} (rows={len(p2_process_df)})", flush=True)

#     csv_path_chunks = os.path.join(p2_DIR, f"pass2_chunks_{contaminant}.csv")
#     p2_chunks_df.to_csv(csv_path_chunks, index=False)
#     print(f"Saved {contaminant} chunks_df:  {csv_path_chunks} (rows={len(p2_chunks_df)})", flush=True)


# ########### save outputs as pkl
# with open(os.path.join(OUT_DIR, "pass_2_process_dfs.pkl"), "wb") as f:
#     pickle.dump(pass_2_process_dfs, f, protocol=pickle.HIGHEST_PROTOCOL)

# with open(os.path.join(OUT_DIR, "pass_2_chunks_dfs.pkl"), "wb") as f:
#     pickle.dump(pass_2_chunks_dfs, f, protocol=pickle.HIGHEST_PROTOCOL)

# print("Saved PKLs:",
#       os.path.join(OUT_DIR, "pass_2_process_dfs.pkl"),
#       os.path.join(OUT_DIR, "pass_2_chunks_dfs.pkl"),
#       flush=True)
