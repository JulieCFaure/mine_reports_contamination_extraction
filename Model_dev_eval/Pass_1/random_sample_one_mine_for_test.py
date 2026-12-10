from pathlib import Path
import json
import re
import pandas as pd


# ============================================================
# Settings
# ============================================================

ROOT = Path(__file__).resolve().parent.parent.parent

INPUT_CSV = (
    ROOT
    / "outputs"
    / "pass1_batch"
    / "Cadia"
    / "pass1_gptoss6"
    / "pass1_consolidated_results.csv"
)

OUTDIR = (
    ROOT
    / "Model_dev_eval"
    / "Pass_1"
    / "Cadia_mine_test"
    / "test_sets_pre_label"
)

OUTDIR.mkdir(parents=True, exist_ok=True)

OUTPUT_JSON = OUTDIR / "pass1_results_2_Cadia.json"

MINE_ID = "Cadia"

N_SAMPLES = 100

RANDOM_SEED = 43


# ============================================================
# Helpers
# ============================================================

def clean(x):
    if x is None:
        return ""

    try:
        if pd.isna(x):
            return ""
    except Exception:
        pass

    return re.sub(r"\s+", " ", str(x)).strip()


def norm(x):
    return clean(x).lower()


def basename(x):
    return str(x).replace("\\", "/").split("/")[-1]


def find_col(df, options):
    for c in options:
        if c in df.columns:
            return c

    return None


# ============================================================
# Run
# ============================================================

if __name__ == "__main__":

    # --------------------------------------------------------
    # Load input
    # --------------------------------------------------------

    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Input CSV not found:\n{INPUT_CSV}"
        )

    df = pd.read_csv(
        INPUT_CSV,
        dtype=str,
        keep_default_na=False,
    )

    print(f"\nLoaded {len(df):,} rows from:")
    print(INPUT_CSV)


    # --------------------------------------------------------
    # Identify columns
    # --------------------------------------------------------

    text_col = find_col(
        df,
        [
            "text",
            "chunk_text",
            "page_content",
            "content",
            "chunk",
            "evidence_text",
        ],
    )

    pdf_col = find_col(
        df,
        [
            "pdf_name",
            "filename",
            "file_name",
            "source",
        ],
    )

    year_col = find_col(
        df,
        [
            "year_pdf",
            "pdf_year",
            "report_year",
            "year",
        ],
    )

    page_col = find_col(
        df,
        [
            "page",
            "page_number",
            "page_num",
        ],
    )

    chunk_col = find_col(
        df,
        [
            "chunk_id",
            "chunk_index",
            "id",
        ],
    )

    if text_col is None:
        raise ValueError(
            "Could not find a text column in the input CSV."
        )


    # --------------------------------------------------------
    # Clean text
    # --------------------------------------------------------

    df["_text"] = df[text_col].map(clean)

    df = df[
        df["_text"] != ""
    ].copy()


    # --------------------------------------------------------
    # Deduplicate Pass 1 result chunks
    # Same logic as all-mines script
    # --------------------------------------------------------

    if pdf_col and chunk_col:

        df["_dedup_key"] = (
            df[pdf_col].map(norm)
            + "||"
            + df[chunk_col].map(clean)
        )

    else:

        df["_dedup_key"] = (
            df["_text"].map(norm)
        )

    df = df.drop_duplicates(
        "_dedup_key",
        keep="first",
    ).copy()

    print(
        f"Unique Cadia Pass 1 chunks available: "
        f"{len(df):,}"
    )


    # --------------------------------------------------------
    # Random sample
    # --------------------------------------------------------

    sampled = (
        df.sample(
            n=min(N_SAMPLES, len(df)),
            random_state=RANDOM_SEED,
        )
        .reset_index(drop=True)
    )


    # --------------------------------------------------------
    # Make Label Studio tasks
    # --------------------------------------------------------

    tasks = []

    for i, row in sampled.iterrows():

        sample_rank = i + 1

        task = {
            "data": {

                "sample_id": (
                    f"pass1_results_Cadia_"
                    f"{sample_rank:02d}"
                ),

                "sample_type": (
                    "pass1_results_random_Cadia"
                ),

                "sample_rank": int(
                    sample_rank
                ),

                "mine_id": MINE_ID,

                "pdf_name": (
                    basename(row[pdf_col])
                    if pdf_col
                    else ""
                ),

                "year_pdf": (
                    clean(row[year_col])
                    if year_col
                    else ""
                ),

                "chunk_id": (
                    clean(row[chunk_col])
                    if chunk_col
                    else clean(row["_dedup_key"])
                ),

                "page": (
                    clean(row[page_col])
                    if page_col
                    else ""
                ),

                "text": clean(
                    row["_text"]
                ),
            }
        }

        tasks.append(task)


    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            tasks,
            f,
            indent=2,
            ensure_ascii=False,
        )


    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print("\n----------------------------------")

    print(
        f"Mine: {MINE_ID}"
    )

    print(
        f"Unique Pass 1 chunks available: "
        f"{len(df):,}"
    )

    print(
        f"Tasks sampled: "
        f"{len(tasks)}"
    )

    print(
        f"Random seed: "
        f"{RANDOM_SEED}"
    )

    print(
        f"Output: "
        f"{OUTPUT_JSON}"
    )

    print("----------------------------------")

    print("\nDone.")