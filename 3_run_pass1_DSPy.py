from DSPySignaturesOptimal_Adapted import ContaminantMentions_gpt_oss_6
from Helper_functions.run_dspy_pass1 import run_pass1_from_saved_faiss

result = run_pass1_from_saved_faiss(
    index_dir="faiss_indexes/faiss_copper_mountain_index", # or "./faiss_hvc_all_index"
    output_dir="./outputs/copper_mountain/pass1_hvcc_gptoss6",
    signature=ContaminantMentions_gpt_oss_6,
    query="mentions of contaminants",
    model="openai/openai/gpt-oss-120b:together",
    max_tokens=4000,
    search_kwargs=3500,
    n_keep_after_dedupe=3000,
)
