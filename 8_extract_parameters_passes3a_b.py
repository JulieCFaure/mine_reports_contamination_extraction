from Helper_functions.run_dspy_pass3 import run_ore_throughput, run_waste_rock_production, run_tailings_production

results_df = run_ore_throughput(
    index_dir="/home/EAWAG/faurejul/GWF_NLP_Code/faiss_indexes/faiss_hvc_all_index",
    output_dir="/home/EAWAG/faurejul/GWF_NLP_Code/outputs/pass3a/hvc",
    query=(
        "ore throughput mill throughput processing rate tonnes per year kt/yr ktonnes"
    ),
    search_kwargs=3,
    max_tokens=4000
)

print(results_df)

waste_rock_df = run_waste_rock_production(
    index_dir="/home/EAWAG/faurejul/GWF_NLP_Code/faiss_indexes/faiss_hvc_all_index",
    output_dir="/home/EAWAG/faurejul/GWF_NLP_Code/outputs/pass3b/hvc",
    query=(
        "waste rock production waste generated waste mined waste disposal waste sent to rock dumps tonnes per year ktons kt/year"
    ),
    search_kwargs=10,
    max_tokens=4000
)

print(waste_rock_df.to_string())


tailings_df = run_tailings_production(
    index_dir="/home/EAWAG/faurejul/GWF_NLP_Code/faiss_indexes/faiss_hvc_all_index",
    output_dir="/home/EAWAG/faurejul/GWF_NLP_Code/outputs/pass3f/hvc",
    query=(
        "annual tailings production tailings generated "
        "total tailings produced tailings tonnes"
    ),
    search_kwargs=10,
)

print(tailings_df.to_string())