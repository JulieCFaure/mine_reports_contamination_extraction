from Helper_functions.DSPySignaturesOptimal_Adapted import ContaminantMentions_gpt_oss_6
from Helper_functions.run_dspy_pass1 import run_pass1_from_saved_faiss

result = run_pass1_from_saved_faiss(
    index_dir="faiss_indexes/faiss_5fa1e40f4635c865df00cd2a_index", # or "./faiss_Cadia_index" or any other index name
    output_dir="./outputs/sensitivity_analysis_hvc/pass1_hvc_gptoss6",
    signature=ContaminantMentions_gpt_oss_6,
    query="mentions of contaminants",
    model="openai/openai/gpt-oss-120b:novita",
    max_tokens=4000,
    search_kwargs=11000,
    n_keep_after_dedupe=10000,
)
