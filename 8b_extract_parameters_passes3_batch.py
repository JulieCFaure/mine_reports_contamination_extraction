import os
import pandas as pd

from Helper_functions.run_dspy_pass3 import (
    run_ore_throughput,
    run_waste_rock_production,
    run_tailings_production,
)


FAISS_ROOT = "/home/EAWAG/faurejul/GWF_NLP_Code/faiss_indexes"
OUTPUT_ROOT = "/home/EAWAG/faurejul/GWF_NLP_Code/outputs"


ORE_QUERY = (
    "ore throughput mill throughput processing rate "
    "tonnes per year kt/yr ktonnes"
)

WASTE_ROCK_QUERY = (
    "waste rock production waste generated waste mined "
    "waste disposal waste sent to rock dumps "
    "tonnes per year ktons kt/year"
)

TAILINGS_QUERY = (
    "annual tailings production tailings generated "
    "total tailings produced tailings tonnes"
)


def get_mine_name(index_dir):
    """Convert faiss_hvc_all_index to hvc."""

    name = os.path.basename(index_dir)
    name = name.removeprefix("faiss_")
    name = name.removesuffix("_index")

    return name


# Find all valid saved FAISS indexes
index_dirs = []

for folder_name in sorted(os.listdir(FAISS_ROOT)):
    index_dir = os.path.join(FAISS_ROOT, folder_name)

    if (
        os.path.isdir(index_dir)
        and os.path.exists(os.path.join(index_dir, "index.faiss"))
        and os.path.exists(os.path.join(index_dir, "index.pkl"))
    ):
        index_dirs.append(index_dir)


print("FAISS indexes found:", len(index_dirs))

summary = []


for mine_number, index_dir in enumerate(index_dirs, start=1):

    mine_name = get_mine_name(index_dir)

    print("\n" + "=" * 70)
    print(f"Mine {mine_number}/{len(index_dirs)}: {mine_name}")
    print("Index:", index_dir)
    print("=" * 70)

    # -------------------------------------------------
    # Ore throughput
    # -------------------------------------------------
    try:
        ore_df = run_ore_throughput(
            index_dir=index_dir,
            output_dir=os.path.join(
                OUTPUT_ROOT,
                "pass3a_batch",
                mine_name,
            ),
            query=ORE_QUERY,
            search_kwargs=50,
            max_tokens=4000,
        )

        summary.append({
            "mine_name": mine_name,
            "extraction": "ore_throughput",
            "rows": len(ore_df),
            "error": "",
        })

        print("Ore-throughput rows:", len(ore_df))

    except Exception as e:
        summary.append({
            "mine_name": mine_name,
            "extraction": "ore_throughput",
            "rows": 0,
            "error": str(e),
        })

        print("Ore-throughput error:", e)

    # -------------------------------------------------
    # Waste-rock production
    # -------------------------------------------------
    try:
        waste_rock_df = run_waste_rock_production(
            index_dir=index_dir,
            output_dir=os.path.join(
                OUTPUT_ROOT,
                "pass3b_batch",
                mine_name,
            ),
            query=WASTE_ROCK_QUERY,
            search_kwargs=50,
            max_tokens=4000,
        )

        summary.append({
            "mine_name": mine_name,
            "extraction": "waste_rock_production",
            "rows": len(waste_rock_df),
            "error": "",
        })

        print("Waste-rock rows:", len(waste_rock_df))

    except Exception as e:
        summary.append({
            "mine_name": mine_name,
            "extraction": "waste_rock_production",
            "rows": 0,
            "error": str(e),
        })

        print("Waste-rock error:", e)

    # -------------------------------------------------
    # Tailings production
    # -------------------------------------------------
    try:
        tailings_df = run_tailings_production(
            index_dir=index_dir,
            output_dir=os.path.join(
                OUTPUT_ROOT,
                "pass3f_batch",
                mine_name,
            ),
            query=TAILINGS_QUERY,
            search_kwargs=50,
            max_tokens=4000,
        )

        summary.append({
            "mine_name": mine_name,
            "extraction": "tailings_production",
            "rows": len(tailings_df),
            "error": "",
        })

        print("Tailings rows:", len(tailings_df))

    except Exception as e:
        summary.append({
            "mine_name": mine_name,
            "extraction": "tailings_production",
            "rows": 0,
            "error": str(e),
        })

        print("Tailings error:", e)


    # Update summary after this mine
    summary_df = pd.DataFrame(summary)

    summary_path = os.path.join(
        OUTPUT_ROOT,
        "pass3_batch_summary.csv",
    )

    summary_df.to_csv(summary_path, index=False)



print("\nBatch complete.")
print("Summary saved:", summary_path)
print(summary_df.to_string(index=False))