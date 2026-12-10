from pathlib import Path
import json
import re
import pandas as pd

# =========================
# Settings
# =========================

ROOT = Path(__file__).resolve().parent.parent.parent

PASS1_ROOT = ROOT / "outputs" / "pass1_batch"
RUN_NAME = "pass1_gptoss6"

OUTDIR = ROOT / "Model_dev_eval" / "Pass_2" / "all_mines_test"
OUTDIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

OUT_PASS1_100 = (
    OUTDIR / "pass1_consolidated_rank1_2_per_mine_100.json"
)

OUT_PASS1_50_EXTRA = (
    OUTDIR / "pass1_consolidated_rank3_extra_1_per_mine_50.json"
)


# =========================
# Helpers
# =========================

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


def make_task(row, sample_id, sample_type, sample_rank):
    return {
        "data": {
            "sample_id": sample_id,
            "sample_type": sample_type,
            "sample_rank": int(sample_rank),
            "mine_id": clean(row.get("mine_id", "")),
            "pdf_name": clean(row.get("pdf_name", "")),
            "year_pdf": clean(row.get("year_pdf", "")),
            "chunk_id": clean(row.get("chunk_id", "")),
            "page": clean(row.get("page", "")),
            "contaminant_name": clean(row.get("contaminant_name", "")),
            "concern": clean(row.get("concern", "")),
            "text": clean(row.get("text", "")),
        }
    }


def save_json(tasks, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(tasks, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(tasks)} tasks to:")
    print(path)


def ranked_sample_per_mine(
    df,
    n_per_mine,
    sample_type,
    id_prefix,
    seed,
):
    tasks = []

    for mine_id, g in df.groupby("mine_id", sort=True):
        g = g.sample(
            frac=1,
            random_state=seed,
        ).reset_index(drop=True)

        g = g.head(n_per_mine)

        for i, row in g.iterrows():
            rank = i + 1
            sample_id = (
                f"{id_prefix}_{clean(mine_id)}_{rank:02d}"
            )

            tasks.append(
                make_task(
                    row=row,
                    sample_id=sample_id,
                    sample_type=sample_type,
                    sample_rank=rank,
                )
            )

    return tasks


# =========================
# Load consolidated Pass 1 chunks
# =========================

def load_pass1_result_chunks():
    csv_files = sorted(
        PASS1_ROOT.glob(
            f"*/{RUN_NAME}/pass1_consolidated_results.csv"
        )
    )

    if not csv_files:
        raise FileNotFoundError(
            "No pass1_consolidated_results.csv files found under:\n"
            f"{PASS1_ROOT}/*/{RUN_NAME}/"
            "pass1_consolidated_results.csv"
        )

    rows = []

    for csv_file in csv_files:
        mine_id = csv_file.parts[-3]

        try:
            df = pd.read_csv(
                csv_file,
                dtype=str,
                keep_default_na=False,
            )
        except Exception as e:
            print(f"Skipping {csv_file}: {e}")
            continue

        if df.empty:
            continue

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

        contaminant_col = "contaminant"
        concern_col = "concern_type"

        if text_col is None:
            print(f"Skipping {csv_file}: no text column")
            continue

        df["_text"] = df[text_col].map(clean)
        df = df[df["_text"] != ""].copy()

        if df.empty:
            continue

        if pdf_col and chunk_col:
            df["_dedup_key"] = (
                df[pdf_col].map(norm)
                + "||"
                + df[chunk_col].map(clean)
            )
        else:
            df["_dedup_key"] = df["_text"].map(norm)

        df = df.drop_duplicates(
            "_dedup_key",
            keep="first",
        )

        for _, r in df.iterrows():
            rows.append(
                {
                    "mine_id": mine_id,
                    "pdf_name": (
                        basename(r[pdf_col])
                        if pdf_col
                        else ""
                    ),
                    "year_pdf": (
                        r[year_col]
                        if year_col
                        else ""
                    ),
                    "page": (
                        r[page_col]
                        if page_col
                        else ""
                    ),
                    "chunk_id": (
                        r[chunk_col]
                        if chunk_col
                        else r["_dedup_key"]
                    ),
                    "contaminant_name": r[contaminant_col],
                    "concern": r[concern_col],
                    "text": r["_text"],
                    "_dedup_key": (
                        f"{mine_id}||{r['_dedup_key']}"
                    ),
                }
            )

    df = pd.DataFrame(rows)

    if df.empty:
        raise ValueError(
            "No usable Pass 1 chunks were loaded."
        )

    df = df.drop_duplicates(
        "_dedup_key",
        keep="first",
    ).copy()

    print(
        f"\nLoaded {len(df):,} unique chunks from "
        "pass1_consolidated_results.csv"
    )

    print(
        f"Mines with Pass 1 chunks: "
        f"{df['mine_id'].nunique()}"
    )

    return df


# =========================
# Run
# =========================

if __name__ == "__main__":
    pass1_df = load_pass1_result_chunks()

    # Select 3 random chunks per mine.
    # Ranks 1-2 go into the main file.
    # Rank 3 goes into the extra file.
    pass1_all = ranked_sample_per_mine(
        df=pass1_df,
        n_per_mine=3,
        sample_type="pass1_consolidated_random_per_mine",
        id_prefix="pass1_consolidated",
        seed=RANDOM_SEED + 1,
    )

    pass1_rank1_2 = [
        task
        for task in pass1_all
        if task["data"]["sample_rank"] <= 2
    ]

    pass1_rank3 = [
        task
        for task in pass1_all
        if task["data"]["sample_rank"] == 3
    ]

    save_json(
        pass1_rank1_2,
        OUT_PASS1_100,
    )

    save_json(
        pass1_rank3,
        OUT_PASS1_50_EXTRA,
    )

    print("\nDone.")
    print(
        "Main Pass 1 file, ranks 1-2:",
        OUT_PASS1_100,
    )
    print(
        "Extra Pass 1 file, rank 3:",
        OUT_PASS1_50_EXTRA,
    )