from pathlib import Path
import pickle
import json
import re
import pandas as pd

# =========================
# Settings
# =========================

ROOT = Path(__file__).resolve().parent.parent.parent

PASS1_ROOT = ROOT / "outputs" / "pass1_batch"
RUN_NAME = "pass1_gptoss6"

OUTDIR = ROOT / "Model_dev_eval" / "Pass_1" / "all_mines_test"
OUTDIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

OUT_DEDUP_50_A = OUTDIR / "pass1_deduped_rank1_1_per_mine_50.json"
OUT_DEDUP_50_B = OUTDIR / "pass1_deduped_rank2_1_per_mine_50.json"

OUT_PASS1_100 = OUTDIR / "pass1_results_rank1_2_per_mine_100.json"
OUT_PASS1_50_EXTRA = OUTDIR / "pass1_results_rank3_extra_1_per_mine_50.json"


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
        for k in ["page_content", "text", "chunk_text", "content", "chunk"]:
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
        if isinstance(doc.get("metadata", None), dict):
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
        for k in ["docs", "documents", "deduped_docs", "docs_pass1_dedup", "data"]:
            if k in obj:
                val = obj[k]
                if isinstance(val, list):
                    return val
                if isinstance(val, pd.DataFrame):
                    return val.to_dict("records")

        return list(obj.values())

    raise ValueError(f"Cannot extract docs from object type: {type(obj)}")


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
            "text": clean(row.get("text", "")),
        }
    }


def save_json(tasks, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(tasks, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(tasks)} tasks to:")
    print(path)


def ranked_sample_per_mine(df, n_per_mine, sample_type, id_prefix, seed):
    tasks = []

    for mine_id, g in df.groupby("mine_id", sort=True):
        g = g.sample(frac=1, random_state=seed).reset_index(drop=True)
        g = g.head(n_per_mine)

        for i, row in g.iterrows():
            rank = i + 1
            sample_id = f"{id_prefix}_{clean(mine_id)}_{rank:02d}"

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
# Load deduped chunks
# =========================

def load_deduped_chunks():
    pkl_files = sorted(PASS1_ROOT.glob(f"*/{RUN_NAME}/docs_pass1_dedup.pkl"))

    if not pkl_files:
        raise FileNotFoundError(
            f"No docs_pass1_dedup.pkl files found under:\n"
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

            mine_id = first(meta, ["mine_id", "mine"]) or mine_id_from_path
            pdf_name = basename(first(meta, ["pdf_name", "filename", "file_name", "source", "path"]))
            year_pdf = first(meta, ["year_pdf", "pdf_year", "report_year", "year"])
            page = first(meta, ["page", "page_number", "page_num"])
            chunk_id = first(meta, ["chunk_id", "chunk_index", "id"]) or f"{mine_id_from_path}_{i}"

            rows.append({
                "mine_id": mine_id,
                "pdf_name": pdf_name,
                "year_pdf": year_pdf,
                "page": page,
                "chunk_id": chunk_id,
                "text": text,
                "_dedup_key": f"{mine_id}||{norm(text)}",
            })

    df = pd.DataFrame(rows)
    df = df.drop_duplicates("_dedup_key", keep="first").copy()

    print(f"\nLoaded {len(df):,} unique chunks from docs_pass1_dedup.pkl")
    print(f"Mines with deduped chunks: {df['mine_id'].nunique()}")

    return df


# =========================
# Load Pass 1 result chunks
# =========================

def load_pass1_result_chunks():
    csv_files = sorted(PASS1_ROOT.glob(f"*/{RUN_NAME}/pass1_results.csv"))

    if not csv_files:
        raise FileNotFoundError(
            f"No pass1_results.csv files found under:\n"
            f"{PASS1_ROOT}/*/{RUN_NAME}/pass1_results.csv"
        )

    rows = []

    for csv_file in csv_files:
        mine_id = csv_file.parts[-3]

        try:
            df = pd.read_csv(csv_file, dtype=str, keep_default_na=False)
        except Exception as e:
            print(f"Skipping {csv_file}: {e}")
            continue

        if df.empty:
            continue

        text_col = find_col(df, ["text", "chunk_text", "page_content", "content", "chunk", "evidence_text"])
        pdf_col = find_col(df, ["pdf_name", "filename", "file_name", "source"])
        year_col = find_col(df, ["year_pdf", "pdf_year", "report_year", "year"])
        page_col = find_col(df, ["page", "page_number", "page_num"])
        chunk_col = find_col(df, ["chunk_id", "chunk_index", "id"])

        if text_col is None:
            print(f"Skipping {csv_file}: no text column")
            continue

        df["_text"] = df[text_col].map(clean)
        df = df[df["_text"] != ""].copy()

        if df.empty:
            continue

        if pdf_col and chunk_col:
            df["_dedup_key"] = df[pdf_col].map(norm) + "||" + df[chunk_col].map(clean)
        else:
            df["_dedup_key"] = df["_text"].map(norm)

        df = df.drop_duplicates("_dedup_key", keep="first")

        for _, r in df.iterrows():
            rows.append({
                "mine_id": mine_id,
                "pdf_name": basename(r[pdf_col]) if pdf_col else "",
                "year_pdf": r[year_col] if year_col else "",
                "page": r[page_col] if page_col else "",
                "chunk_id": r[chunk_col] if chunk_col else r["_dedup_key"],
                "text": r["_text"],
                "_dedup_key": f"{mine_id}||{r['_dedup_key']}",
            })

    df = pd.DataFrame(rows)
    df = df.drop_duplicates("_dedup_key", keep="first").copy()

    print(f"\nLoaded {len(df):,} unique chunks from pass1_results.csv")
    print(f"Mines with Pass 1 result chunks: {df['mine_id'].nunique()}")

    return df


# =========================
# Run
# =========================

if __name__ == "__main__":
    dedup_df = load_deduped_chunks()
    pass1_df = load_pass1_result_chunks()

    # Deduped: 2 ranked samples per mine, saved as two separate 50-task files
    dedup_all = ranked_sample_per_mine(
        df=dedup_df,
        n_per_mine=2,
        sample_type="deduped_random_per_mine",
        id_prefix="deduped",
        seed=RANDOM_SEED,
    )

    dedup_rank1 = [t for t in dedup_all if t["data"]["sample_rank"] == 1]
    dedup_rank2 = [t for t in dedup_all if t["data"]["sample_rank"] == 2]

    # Pass 1 results: 3 ranked samples per mine
    # ranks 1-2 = main 100
    # rank 3 = extra 50
    pass1_all = ranked_sample_per_mine(
        df=pass1_df,
        n_per_mine=3,
        sample_type="pass1_results_random_per_mine",
        id_prefix="pass1_results",
        seed=RANDOM_SEED + 1,
    )

    pass1_rank1_2 = [t for t in pass1_all if t["data"]["sample_rank"] <= 2]
    pass1_rank3 = [t for t in pass1_all if t["data"]["sample_rank"] == 3]

    save_json(dedup_rank1, OUT_DEDUP_50_A)
    save_json(dedup_rank2, OUT_DEDUP_50_B)
    save_json(pass1_rank1_2, OUT_PASS1_100)
    save_json(pass1_rank3, OUT_PASS1_50_EXTRA)

    print("\nDone.")
    print("\nExpected outputs:")
    print("50 deduped rank 1:", OUT_DEDUP_50_A)
    print("50 deduped rank 2:", OUT_DEDUP_50_B)
    print("100 Pass 1 results ranks 1-2:", OUT_PASS1_100)
    print("50 Pass 1 results rank 3:", OUT_PASS1_50_EXTRA)