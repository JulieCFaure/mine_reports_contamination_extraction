from pathlib import Path

from Helper_functions.DSPySignaturesOptimal_Adapted import ContaminantMentions_gpt_oss_6
from Helper_functions.run_dspy_pass1 import run_pass1_from_saved_faiss


INDEXES_ROOT = Path("faiss_indexes_NEW")
OUTPUTS_ROOT = Path("outputs/pass1_batch")
RUN_NAME = "pass1_gptoss6"


indexes_to_process = [
    folder
    for folder in sorted(INDEXES_ROOT.iterdir())
    if (
        folder.is_dir()
        and (folder / "index.faiss").exists()
        and (folder / "index.pkl").exists()
    )
]

print(f"Valid FAISS indexes to process: {len(indexes_to_process)}")


for index_dir in indexes_to_process:
    mine_name = (
        index_dir.name
        .removeprefix("faiss_")
        .removesuffix("_all_index")
        .removesuffix("_index")
    )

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


print("\nFinished processing all FAISS indexes.")