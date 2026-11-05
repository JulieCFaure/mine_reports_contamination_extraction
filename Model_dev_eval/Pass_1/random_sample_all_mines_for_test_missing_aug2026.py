from pathlib import Path
import pickle
import json
import re
import pandas as pd


# ============================================================
# Settings
# ============================================================

ROOT = Path("/home/EAWAG/faurejul/GWF_NLP_Code")

PASS1_ROOT = ROOT / "outputs" / "pass1_batch"
RUN_NAME = "pass1_gptoss6"

# Existing test sets used to identify mines already tested
OLD_TEST_DIR = (
    ROOT
    / "Model_dev_eval"
    / "Pass_1"
    / "all_mines_test"
    / "test_sets_pre_label"
)

# New output folder
OUTDIR = (
    ROOT
    / "Model_dev_eval"
    / "Pass_1"
    / "all_mines_test"
    / "test_sets_pre_label_new_mines_aug2026"
)

OUTDIR.mkdir(parents=True, exist_ok=True)

# Output files
OUT_DEDUP_NEW = OUTDIR / "deduped_2_per_new_mine.json"
OUT_PASS1_NEW = OUTDIR / "pass1_results_2_per_new_mine.json"

RANDOM_SEED = 42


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


def first(meta, keys):
    if not isinstance(meta, dict):
        return ""

    for k in keys:
        v = clean(meta.get(k, ""))

        if v:
            return v

    return ""


def get_doc_text(doc):
    if hasattr(doc, "page_content"):
        return clean(doc.page_content)

    if isinstance(doc, dict):
        for k in [
            "page_content",
            "text",
            "chunk_text",
            "content",
            "chunk",
        ]:
            v = clean(doc.get(k, ""))

            if v:
                return v

    return clean(doc)


def get_doc_meta(doc):
    if hasattr(doc, "metadata"):
        meta = getattr(doc, "metadata", {}) or {}

        if isinstance(meta, dict):
            return meta

    if isinstance(doc, dict):
        if isinstance(doc.get("metadata"), dict):
            return doc["metadata"]

        return doc

    return {}


def extract_docs(obj):
    if isinstance(obj, list):
        return obj

    if isinstance(obj, pd.DataFrame):
        return obj.to_dict("records")

    if isinstance(obj, tuple):
        for item in obj:
            if isinstance(item, list):
                return item

            if isinstance(item, pd.DataFrame):
                return item.to_dict("records")

    if isinstance(obj, dict):
        for k in [
            "docs",
            "documents",
            "deduped_docs",
            "docs_pass1_dedup",
            "data",
        ]:
            if k in obj:
                val = obj[k]

                if isinstance(val, list):
                    return val

                if isinstance(val, pd.DataFrame):
                    return val.to_dict("records")

        return list(obj.values())

    raise ValueError(
        f"Cannot extract docs from object type: {type(obj)}"
    )


def find_col(df, options):
    for c in options:
        if c in df.columns:
            return c

    return None


# ============================================================
# Get mine IDs already represented in old test sets
# ============================================================

def load_existing_mine_ids():
    mine_ids = set()

    json_files = sorted(OLD_TEST_DIR.glob("*.json"))

    if not json_files:
        raise FileNotFoundError(
            f"No JSON files found in:\n{OLD_TEST_DIR}"
        )

    print("\nReading existing test sets:")

    for json_file in json_files:
        print(f"  {json_file.name}")

        with open(json_file, "r", encoding="utf-8") as f:
            tasks = json.load(f)

        for task in tasks:
            mine_id = clean(
                task.get("data", {}).get("mine_id", "")
            )

            if mine_id:
                mine_ids.add(mine_id)

    print(f"\nExisting test-set mines: {len(mine_ids)}")

    return mine_ids


# ============================================================
# Load deduped chunks
# ============================================================

def load_deduped_chunks():
    pkl_files = sorted(
        PASS1_ROOT.glob(
            f"*/{RUN_NAME}/docs_pass1_dedup.pkl"
        )
    )

    if not pkl_files:
        raise FileNotFoundError(
            "No docs_pass1_dedup.pkl files found under:\n"
            f"{PASS1_ROOT}/*/{RUN_NAME}/docs_pass1_dedup.pkl"
        )

    rows = []

    for pkl_file in pkl_files:
        mine_id_from_path = pkl_file.parts[-3]

        with open(pkl_file, "rb") as f:
            obj = pickle.load(f)

        docs = extract_docs(obj)

        for i, doc in enumerate(docs):
            text = get_doc_text(doc)

            if not text:
                continue

            meta = get_doc_meta(doc)

            mine_id = (
                first(meta, ["mine_id", "mine"])
                or mine_id_from_path
            )

            pdf_name = basename(
                first(
                    meta,
                    [
                        "pdf_name",
                        "filename",
                        "file_name",
                        "source",
                        "path",
                    ],
                )
            )

            year_pdf = first(
                meta,
                [
                    "year_pdf",
                    "pdf_year",
                    "report_year",
                    "year",
                ],
            )

            page = first(
                meta,
                [
                    "page",
                    "page_number",
                    "page_num",
                ],
            )

            chunk_id = (
                first(
                    meta,
                    [
                        "chunk_id",
                        "chunk_index",
                        "id",
                    ],
                )
                or f"{mine_id_from_path}_{i}"
            )

            rows.append(
                {
                    "mine_id": mine_id,
                    "pdf_name": pdf_name,
                    "year_pdf": year_pdf,
                    "page": page,
                    "chunk_id": chunk_id,
                    "text": text,
                    "_dedup_key": (
                        f"{mine_id}||{norm(text)}"
                    ),
                }
            )

    df = pd.DataFrame(rows)

    df = df.drop_duplicates(
        "_dedup_key",
        keep="first",
    ).copy()

    print(
        f"\nLoaded {len(df):,} unique deduped chunks "
        f"from {df['mine_id'].nunique()} mines."
    )

    return df


# ============================================================
# Load Pass 1 result chunks
# ============================================================

def load_pass1_result_chunks():
    csv_files = sorted(
        PASS1_ROOT.glob(
            f"*/{RUN_NAME}/pass1_results.csv"
        )
    )

    if not csv_files:
        raise FileNotFoundError(
            "No pass1_results.csv files found under:\n"
            f"{PASS1_ROOT}/*/{RUN_NAME}/pass1_results.csv"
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

        if text_col is None:
            print(f"Skipping {csv_file}: no text column")
            continue

        df["_text"] = df[text_col].map(clean)

        df = df[
            df["_text"] != ""
        ].copy()

        if df.empty:
            continue

        # Prefer PDF + chunk ID for identifying duplicate Pass 1 rows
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

                    "text": r["_text"],

                    "_dedup_key": (
                        f"{mine_id}||{r['_dedup_key']}"
                    ),
                }
            )

    df = pd.DataFrame(rows)

    df = df.drop_duplicates(
        "_dedup_key",
        keep="first",
    ).copy()

    print(
        f"\nLoaded {len(df):,} unique Pass 1 result chunks "
        f"from {df['mine_id'].nunique()} mines."
    )

    return df


# ============================================================
# Make Label Studio task
# ============================================================

def make_task(
    row,
    sample_rank,
    sample_type,
    id_prefix,
):
    mine_id = clean(row["mine_id"])

    return {
        "data": {
            "sample_id": (
                f"{id_prefix}_{mine_id}_{sample_rank:02d}"
            ),
            "sample_type": sample_type,
            "sample_rank": int(sample_rank),
            "mine_id": mine_id,
            "pdf_name": clean(
                row.get("pdf_name", "")
            ),
            "year_pdf": clean(
                row.get("year_pdf", "")
            ),
            "chunk_id": clean(
                row.get("chunk_id", "")
            ),
            "page": clean(
                row.get("page", "")
            ),
            "text": clean(
                row.get("text", "")
            ),
        }
    }


# ============================================================
# Run
# ============================================================

if __name__ == "__main__":

    # --------------------------------------------------------
    # Existing mine IDs
    # --------------------------------------------------------

    existing_mine_ids = load_existing_mine_ids()


    # --------------------------------------------------------
    # DEDUPED CHUNKS
    # --------------------------------------------------------

    dedup_df = load_deduped_chunks()

    # Only mines not present in old test sets
    dedup_new_df = dedup_df[
        ~dedup_df["mine_id"].isin(existing_mine_ids)
    ].copy()

    dedup_new_mines = sorted(
        dedup_new_df["mine_id"].unique()
    )

    print(
        f"\nNew mines with deduped chunks: "
        f"{len(dedup_new_mines)}"
    )

    for mine_id in dedup_new_mines:
        print(f"  {mine_id}")

    dedup_tasks = []

    for mine_id, g in dedup_new_df.groupby(
        "mine_id",
        sort=True,
    ):

        sampled = (
            g.sample(
                frac=1,
                random_state=RANDOM_SEED,
            )
            .head(2)
            .reset_index(drop=True)
        )

        for i, row in sampled.iterrows():

            dedup_tasks.append(
                make_task(
                    row=row,
                    sample_rank=i + 1,
                    sample_type="deduped_random_new_mines",
                    id_prefix="deduped_new",
                )
            )

    with open(
        OUT_DEDUP_NEW,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            dedup_tasks,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("\n----------------------------------")
    print(
        f"New mines with deduped chunks: "
        f"{len(dedup_new_mines)}"
    )
    print(
        f"Deduped tasks saved: "
        f"{len(dedup_tasks)}"
    )
    print(
        f"Output: {OUT_DEDUP_NEW}"
    )
    print("----------------------------------")


    # --------------------------------------------------------
    # PASS 1 RESULT CHUNKS
    # --------------------------------------------------------

    pass1_df = load_pass1_result_chunks()

    # Again, only mines not present in old test sets
    pass1_new_df = pass1_df[
        ~pass1_df["mine_id"].isin(existing_mine_ids)
    ].copy()

    pass1_new_mines = sorted(
        pass1_new_df["mine_id"].unique()
    )

    print(
        f"\nNew mines with Pass 1 results: "
        f"{len(pass1_new_mines)}"
    )

    for mine_id in pass1_new_mines:
        print(f"  {mine_id}")

    pass1_tasks = []

    for mine_id, g in pass1_new_df.groupby(
        "mine_id",
        sort=True,
    ):

        sampled = (
            g.sample(
                frac=1,
                random_state=RANDOM_SEED + 1,
            )
            .head(2)
            .reset_index(drop=True)
        )

        for i, row in sampled.iterrows():

            pass1_tasks.append(
                make_task(
                    row=row,
                    sample_rank=i + 1,
                    sample_type="pass1_results_random_new_mines",
                    id_prefix="pass1_results_new",
                )
            )

    with open(
        OUT_PASS1_NEW,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            pass1_tasks,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("\n----------------------------------")
    print(
        f"New mines with Pass 1 results: "
        f"{len(pass1_new_mines)}"
    )
    print(
        f"Pass 1 tasks saved: "
        f"{len(pass1_tasks)}"
    )
    print(
        f"Output: {OUT_PASS1_NEW}"
    )
    print("----------------------------------")


    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\nDone.")

    print("\nFiles created:")

    print(
        f"1. {OUT_DEDUP_NEW}"
    )

    print(
        f"2. {OUT_PASS1_NEW}"
    )