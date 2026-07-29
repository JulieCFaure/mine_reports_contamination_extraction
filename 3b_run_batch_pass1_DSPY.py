from pathlib import Path

from DSPySignaturesOptimal_Adapted import ContaminantMentions_gpt_oss_6
from Helper_functions.run_dspy_pass1 import run_pass1_from_saved_faiss


OLD_INDEXES_ROOT = Path("faiss_indexes")
NEW_INDEXES_ROOT = Path("faiss_indexes_NEW")

OUTPUTS_ROOT = Path("outputs/pass1_batch")
RUN_NAME = "pass1_gptoss6"


# Exact folder names already processed
old_index_names = {
    folder.name
    for folder in OLD_INDEXES_ROOT.iterdir()
    if folder.is_dir()
}

# Folders present only in faiss_indexes_NEW
indexes_to_process = [
    folder
    for folder in sorted(NEW_INDEXES_ROOT.iterdir())
    if folder.is_dir() and folder.name not in old_index_names
]

print(f"New indexes to process: {len(indexes_to_process)}")

for index_dir in indexes_to_process:
    # Used only for the output folder name
    mine_name = index_dir.name.removeprefix("faiss_").removesuffix("_index")

    output_dir = OUTPUTS_ROOT / mine_name / RUN_NAME

    print("\n" + "=" * 70)
    print(f"Mine:   {mine_name}")
    print(f"Index:  {index_dir}")
    print(f"Output: {output_dir}")
    print("=" * 70)

    run_pass1_from_saved_faiss(
        index_dir=str(index_dir),
        output_dir=str(output_dir),
        signature=ContaminantMentions_gpt_oss_6,
        query="mentions of contaminants",
        model="openai/openai/gpt-oss-120b:together",
        max_tokens=4000,
        search_kwargs=3500,
        n_keep_after_dedupe=3000,
    )

print("\nFinished processing all new FAISS indexes.")

###############################################3 old script to process the old folder with mines A-H  #################################3
# from pathlib import Path

# from DSPySignaturesOptimal_Adapted import ContaminantMentions_gpt_oss_6
# from Helper_functions.run_dspy_pass1 import run_pass1_from_saved_faiss


# INDEXES_ROOT = Path("faiss_indexes")
# OUTPUTS_ROOT = Path("outputs/pass1_batch")
# RUN_NAME = "pass1_gptoss6"


# for index_dir in sorted(INDEXES_ROOT.iterdir()):
#     # Ignore files and process only folders
#     if not index_dir.is_dir():
#         continue

#     # Example:
#     # faiss_copper_mountain_index -> copper_mountain
#     mine_name = index_dir.name

#     if mine_name.startswith("faiss_"):
#         mine_name = mine_name[len("faiss_"):]

#     if mine_name.endswith("_index"):
#         mine_name = mine_name[:-len("_index")]

#     output_dir = OUTPUTS_ROOT / mine_name / RUN_NAME

#     print("\n" + "=" * 70)
#     print(f"Index:  {index_dir}")
#     print(f"Output: {output_dir}")
#     print("=" * 70)

#     result = run_pass1_from_saved_faiss(
#         index_dir=str(index_dir),
#         output_dir=str(output_dir),
#         signature=ContaminantMentions_gpt_oss_6,
#         query="mentions of contaminants",
#         model="openai/openai/gpt-oss-120b:together",
#         max_tokens=4000,
#         search_kwargs=3500,
#         n_keep_after_dedupe=3000,
#     )

# print("\nFinished processing all FAISS indexes.")