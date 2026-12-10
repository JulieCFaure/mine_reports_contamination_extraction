from pathlib import Path
import json
import re
import pandas as pd


# =========================
# Settings
# =========================

ROOT = Path(__file__).resolve().parent.parent.parent

MINE_ID = "Cadia"
RUN_NAME = "pass1_gptoss6"
RANDOM_SEED = 42
N_SAMPLES = 100

PASS1_FILE = (
    ROOT
    / "outputs"
    / "pass1_batch"
    / MINE_ID
    / RUN_NAME
    / "pass1_consolidated_results.csv"
)

OUTDIR = (
    ROOT
    / "Model_dev_eval"
    / "Pass_2"
    / "Cadia_mine_test"
)
OUTDIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = (
    OUTDIR
    / "pass1_consolidated_Cadia_random_100.json"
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
    for column in options:
        if column in df.columns:
            return column
    return None


def make_task(row, sample_id, sample_rank):
    return {
        "data": {
            "sample_id": sample_id,
            "sample_type": "pass1_consolidated_random_Cadia",
            "sample_rank": int(sample_rank),
            "mine_id": clean(row.get("mine_id", "")),
            "pdf_name": clean(row.get("pdf_name", "")),
            "year_pdf": clean(row.get("year_pdf", "")),
            "chunk_id": clean(row.get("chunk_id", "")),
            "page": clean(row.get("page", "")),
            "contaminant_name": clean(
                row.get("contaminant_name", "")
            ),
            "concern": clean(row.get("concern", "")),
            "text": clean(row.get("text", "")),
        }
    }


def save_json(tasks, path):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            tasks,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print(f"Saved {len(tasks)} tasks to:")
    print(path)


# =========================
# Load Cadia Pass 1 chunks
# =========================

def load_cadia_pass1_chunks():
    if not PASS1_FILE.exists():
        raise FileNotFoundError(
            "Cadia Pass 1 results were not found:\n"
            f"{PASS1_FILE}"
        )

    df = pd.read_csv(
        PASS1_FILE,
        dtype=str,
        keep_default_na=False,
    )

    if df.empty:
        raise ValueError(
            f"The Cadia results file is empty:\n{PASS1_FILE}"
        )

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

    contaminant_col = find_col(
        df,
        [
            "contaminant",
            "contaminant_name",
        ],
    )

    concern_col = find_col(
        df,
        [
            "concern_type",
            "concern",
        ],
    )

    if text_col is None:
        raise ValueError(
            "No usable text column was found in:\n"
            f"{PASS1_FILE}"
        )

    df["_text"] = df[text_col].map(clean)
    df = df[df["_text"] != ""].copy()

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
    ).copy()

    rows = []

    for _, row in df.iterrows():
        rows.append(
            {
                "mine_id": MINE_ID,
                "pdf_name": (
                    basename(row[pdf_col])
                    if pdf_col
                    else ""
                ),
                "year_pdf": (
                    row[year_col]
                    if year_col
                    else ""
                ),
                "page": (
                    row[page_col]
                    if page_col
                    else ""
                ),
                "chunk_id": (
                    row[chunk_col]
                    if chunk_col
                    else row["_dedup_key"]
                ),
                "contaminant_name": (
                    row[contaminant_col]
                    if contaminant_col
                    else ""
                ),
                "concern": (
                    row[concern_col]
                    if concern_col
                    else ""
                ),
                "text": row["_text"],
            }
        )

    cadia_df = pd.DataFrame(rows)

    print(
        f"Loaded {len(cadia_df):,} unique Cadia chunks."
    )

    return cadia_df


# =========================
# Run
# =========================

if __name__ == "__main__":
    cadia_df = load_cadia_pass1_chunks()

    if len(cadia_df) < N_SAMPLES:
        raise ValueError(
            f"Requested {N_SAMPLES} chunks, but only "
            f"{len(cadia_df)} unique Cadia chunks are available."
        )

    sampled_df = (
        cadia_df.sample(
            n=N_SAMPLES,
            random_state=RANDOM_SEED,
        )
        .reset_index(drop=True)
    )

    tasks = []

    for index, row in sampled_df.iterrows():
        rank = index + 1
        sample_id = f"pass1_Cadia_{rank:03d}"

        tasks.append(
            make_task(
                row=row,
                sample_id=sample_id,
                sample_rank=rank,
            )
        )

    save_json(
        tasks,
        OUTPUT_FILE,
    )

    print("\nDone.")
    print("Cadia test file:", OUTPUT_FILE)