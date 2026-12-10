import os, hashlib, json, ast
import pandas as pd
from .evidence_check import evidence_matches
import numpy as np
import time, random
from litellm.exceptions import InternalServerError

def get_doc_page_number(doc):
    """
    Extract page number from LangChain Document metadata.

    Note:
    - LangChain/PyPDF often stores page as 0-indexed under metadata["page"].
    - So if key == "page", we add +1 for human-readable PDF page numbers.
    """
    meta = getattr(doc, "metadata", {}) or {}

    for key in ["page_number", "pdf_page", "page_num", "start_page", "page"]:
        page = meta.get(key, "")

        if page not in [None, ""]:
            if key == "page":
                try:
                    return int(page) + 1
                except Exception:
                    return page
            return page

    return ""


def _add_evidence_match(df: pd.DataFrame) -> pd.DataFrame:
    # Always create as real boolean dtype up front
    df["evidence_match"] = False  # bool scalar -> bool column

    if df.empty or "evidence" not in df.columns or "chunk_text" not in df.columns:
        return df

    mask = (
        df["evidence"].notna()
        & df["evidence"].astype(str).str.strip().ne("")
        & df["evidence"].astype(str).str.lower().ne("nan")
        & df["chunk_text"].notna()
        & df["chunk_text"].astype(str).str.strip().ne("")
    )

    if not mask.any():
        return df

    # Make sure vals is a 1D boolean array (never [], never list-of-lists)
    vals = np.fromiter(
        (bool(evidence_matches(t, e)) for t, e in zip(df.loc[mask, "chunk_text"], df.loc[mask, "evidence"])),
        dtype=bool,
        count=int(mask.sum())
    )

    df.loc[mask, "evidence_match"] = vals
    return df


## function added on 2/18/2026 to avoid crashes just because of one error on a chunk
def call_prog_with_retries(prog, *, max_tries=8, base_sleep=2.0, jitter=0.5, **kwargs):
    """
    Retry transient LLM failures (500s, timeouts, overload) with exponential backoff.
    """
    for attempt in range(1, max_tries + 1):
        try:
            return prog(**kwargs)
        except Exception as e:
            msg = str(e)

            retryable = (
                isinstance(e, InternalServerError)
                or "Error code: 500" in msg
                or "server_error" in msg
                or "Internal server error" in msg
                or "timeout" in msg.lower()
                or "temporarily" in msg.lower()
                or "overloaded" in msg.lower()
            )

            if (not retryable) or attempt == max_tries:
                raise

            sleep_s = base_sleep * (2 ** (attempt - 1)) + random.random() * jitter
            print(f"[WARN] LLM error (attempt {attempt}/{max_tries}): {msg[:200]} ... sleeping {sleep_s:.1f}s")
            time.sleep(sleep_s)
##


def dedupe_docs(docs):  # here we deduplicate when text is identical and year is the same. meanining if there is an identical measurement at differetn years, we keep the chunk
    """Exact-text dedupe within each year, regardless of PDF name."""
    seen = set()
    out = []

    for d in docs:
        meta = getattr(d, "metadata", {}) or {}

        year = meta.get("year", "")
        text_norm = " ".join((getattr(d, "page_content", "") or "").split())
        h = hashlib.md5(text_norm.encode("utf-8")).hexdigest()

        key = (year, h)

        if key in seen:
            continue

        seen.add(key)
        out.append(d)

    return out

def loads_array_robust(s, default=None):
    """Parse the outermost [...] array from model output. Returns a Python list."""
    if default is None:
        default = []
    if s is None:
        return default

    s = str(s).strip()
    start = s.find("[")
    end = s.rfind("]")
    if start == -1 or end == -1 or end < start:
        return default

    arr = s[start:end+1]
    try:
        x = json.loads(arr)
        return x if isinstance(x, list) else default
    except Exception:
        try:
            x = ast.literal_eval(arr)
            return x if isinstance(x, list) else default
        except Exception:
            return default

# ## Functions to create dfs in the different passes
# def make_process_df_second_pass(
#     docs,
#     proc_prog,
#     contaminant
# ):
#     """
#     As close as possible to your original 'mo_process_df' construction:
#     - loops over enumerate(docs)
#     - calls proc_prog(contaminant=..., text=txt)
#     - parses res.details_json with loads_array_robust
#     - builds location_or_process = location + " | " + associated_process
#     - returns df with exact cols
#     """

#     # expected output columns (include year_pdf + chunk_id)
#     cols = ["pdf_name","year_pdf","chunk_id","location_or_process","concern_type",
#             "limit_exceeded","concentration","mitigation_methods","evidence","context","confidence"]

#     dfs = []

#     for chunk_id, doc in enumerate(docs):
#         dd = dict(doc)

#         meta = dd.get("metadata", {}) or {}
#         source = meta.get("source", "unknown.pdf")
#         pdf_name = os.path.basename(source)
#         year = meta.get("year", None)

#         txt = dd.get("page_content", "") or ""

#         res = proc_prog(contaminant=contaminant, text=txt)

#         rows = loads_array_robust(getattr(res, "details_json", None), default=[])
#         df = pd.DataFrame(rows)

#         if df.empty:
#             continue

#         # ensure raw fields exist
#         for c in ["location", "associated_process", "concern_type", "limit_exceeded",
#                   "concentration", "mitigation_methods", "evidence", "context", "confidence"]:
#             if c not in df.columns:
#                 df[c] = None

#         # build combined location/process field
#         loc = df["location"].fillna("").astype(str).str.strip()
#         proc = df["associated_process"].fillna("").astype(str).str.strip()
#         df["location_or_process"] = (loc + proc.apply(lambda x: f" | {x}" if x else "")).str.strip(" |")

#         # drop rows with neither location nor process
#         df = df[df["location_or_process"].str.strip() != ""]

#         # add identifiers like your other script
#         df.insert(0, "pdf_name", pdf_name)
#         df.insert(1, "year_pdf", year)
#         df.insert(2, "chunk_id", chunk_id)

#         # keep only desired columns (and avoid crashes if missing)
#         for c in cols:
#             if c not in df.columns:
#                 df[c] = None

#         dfs.append(df[cols])

#     process_df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(columns=cols)
#     return process_df


def make_process_df_second_pass(docs, proc_prog, contaminant):
    """
    As close as possible to your original construction, but:
      - process_df includes chunk_text + evidence_match
      - also returns chunks_df (1 row per chunk with raw JSON)
    """

    process_cols = [
        "pdf_name","year_pdf","chunk_id","page_number", "chunk_text",
        "location_or_process","concern_type","limit_exceeded","concentration",
        "mitigation_methods","evidence","evidence_match","context","confidence"
    ]

    chunks_cols = ["pdf_name","year_pdf","chunk_id", "page_number", "chunk_text","details_json_raw"]

    process_dfs = []
    chunk_rows = []

    for chunk_id, doc in enumerate(docs):
        dd = dict(doc)

        meta = dd.get("metadata", {}) or {}
        source = meta.get("source", "unknown.pdf")
        pdf_name = os.path.basename(source)
        year = meta.get("year", None)

        txt = dd.get("page_content", "") or ""
        page_number = get_doc_page_number(doc)

        # LLM call
        res = proc_prog(contaminant=contaminant, text=txt)

        # store raw JSON for chunks_df (always one row per chunk)
        raw_json = getattr(res, "details_json", None)
        if isinstance(raw_json, (dict, list)):
            details_json_raw = json.dumps(raw_json, ensure_ascii=False)
        else:
            details_json_raw = "" if raw_json is None else str(raw_json)

        chunk_rows.append({
            "pdf_name": pdf_name,
            "year_pdf": year,
            "chunk_id": chunk_id,
            "page_number": page_number,
            "chunk_text": txt,
            "details_json_raw": details_json_raw
        })

        # explode details_json into process_df rows (your current behavior)
        rows = loads_array_robust(raw_json, default=[])
        df = pd.DataFrame(rows)

        if df.empty:
            continue

        # ensure raw fields exist
        for c in ["location", "associated_process", "concern_type", "limit_exceeded",
                  "concentration", "mitigation_methods", "evidence", "context", "confidence"]:
            if c not in df.columns:
                df[c] = None

        # build combined location/process field
        loc = df["location"].fillna("").astype(str).str.strip()
        proc = df["associated_process"].fillna("").astype(str).str.strip()
        df["location_or_process"] = (loc + proc.apply(lambda x: f" | {x}" if x else "")).str.strip(" |")

        # drop rows with neither location nor process (keep your existing behavior)
        df = df[df["location_or_process"].astype(str).str.strip() != ""]

        # add identifiers + chunk text
        df.insert(0, "pdf_name", pdf_name)
        df.insert(1, "year_pdf", year)
        df.insert(2, "chunk_id", chunk_id)
        df.insert(3, "page_number", page_number)
        df.insert(4, "chunk_text", txt)

        # use your existing function directly (requires evidence + chunk_text)
        df = _add_evidence_match(df)

        # keep only desired columns (avoid crashes if missing)
        for c in process_cols:
            if c not in df.columns:
                df[c] = None

        process_dfs.append(df[process_cols])

    process_df = pd.concat(process_dfs, ignore_index=True) if process_dfs else pd.DataFrame(columns=process_cols)
    chunks_df  = pd.DataFrame(chunk_rows, columns=chunks_cols)

    return process_df, chunks_df

## Pass 3

# -----------------------
# Pass 3c: Waste rock
# -----------------------
def run_wr_extraction(
    contaminant,
    docs,
    prog,
    *,
    require_presence: bool = False,
    pdf_source_key: str = "source",
    year_key: str = "year",
    default_statistic: str = "unknown",
) -> pd.DataFrame:
    """
    Run waste-rock extraction and return a tidy DataFrame with evidence_match.
    """
    rows = []
    for chunk_id, doc in enumerate(docs):
        meta = getattr(doc, "metadata", {}) or {}
        txt  = getattr(doc, "page_content", "") or ""
        page_number = get_doc_page_number(doc)

        try:
            res = call_prog_with_retries(prog, contaminant=contaminant, text=txt)
        except Exception as e:
            rows.append({
                "pdf_name": os.path.basename(meta.get(pdf_source_key, "unknown.pdf")),
                "year_pdf": meta.get(year_key, None),
                "chunk_id": chunk_id,
                "page_number": page_number,
                "chunk_text": txt,

                "contaminant": contaminant,
                "presence": False,

                "value": "",
                "units": "",
                "phase": "",
                "rock_type": "",
                "statistic": "error",
                "time_basis": "",
                "evidence": "",
                "confidence": None,
                "reasoning": f"LLM_call_failed: {type(e).__name__}: {str(e)[:200]}",
            })
            continue

        if require_presence and not getattr(res, "presence", False):
            continue

        rows.append({
            "pdf_name": os.path.basename(meta.get(pdf_source_key, "unknown.pdf")),
            "year_pdf": meta.get(year_key, None),
            "chunk_id": chunk_id,
            "page_number": page_number,
            "chunk_text": txt,

            "contaminant": contaminant,
            "presence": bool(getattr(res, "presence", False)),

            "value": getattr(res, "value", ""),
            "units": getattr(res, "units", ""),
            "phase": getattr(res, "phase", ""),
            "rock_type": getattr(res, "rock_type", ""),

            "statistic": getattr(res, "statistic", default_statistic),
            "time_basis": getattr(res, "time_basis", ""),

            "evidence": getattr(res, "evidence", ""),
            "confidence": getattr(res, "confidence", None),
            "reasoning": getattr(res, "reasoning", ""),
        })

    df = pd.DataFrame(rows)
    df = _add_evidence_match(df)

    cols = [
        "pdf_name","year_pdf","chunk_id", "page_number", "chunk_text",
        "contaminant","presence",
        "value","units","phase","rock_type",
        "statistic","time_basis",
        "evidence","evidence_match","confidence","reasoning",
    ]
    return df.reindex(columns=[c for c in cols if c in df.columns])


# -----------------------
# Pass 3d: Ore/head grade
# -----------------------
def run_ore_grade_extraction(
    contaminant,
    docs,
    prog,
    *,
    require_presence: bool = False,
    pdf_source_key: str = "source",
    year_key: str = "year",
    default_statistic: str = "unknown",
) -> pd.DataFrame:
    """
    Run ore/head-grade extraction and return a tidy DataFrame with evidence_match.
    """
    rows = []
    for chunk_id, doc in enumerate(docs):
        meta = getattr(doc, "metadata", {}) or {}
        txt  = getattr(doc, "page_content", "") or ""
        page_number = get_doc_page_number(doc)

        try:
            res = call_prog_with_retries(prog, contaminant=contaminant, text=txt)
        except Exception as e:
            rows.append({
                "pdf_name": os.path.basename(meta.get(pdf_source_key, "unknown.pdf")),
                "year_pdf": meta.get(year_key, None),
                "chunk_id": chunk_id,
                "page_number": page_number,
                "chunk_text": txt,

                "contaminant": contaminant,
                "presence": False,

                "value": "",
                "statistic": "error",
                "time_basis": "",
                "evidence": "",
                "confidence": None,
                "reasoning": f"LLM_call_failed: {type(e).__name__}: {str(e)[:200]}",
            })
            continue

        rows.append({
            "pdf_name": os.path.basename(meta.get(pdf_source_key, "unknown.pdf")),
            "year_pdf": meta.get(year_key, None),
            "chunk_id": chunk_id,
            "page_number": page_number,
            "chunk_text": txt,

            "contaminant": contaminant,
            "presence": bool(getattr(res, "presence", False)),

            "value": getattr(res, "value", ""),
            "statistic": getattr(res, "statistic", default_statistic),
            "time_basis": getattr(res, "time_basis", ""),

            "evidence": getattr(res, "evidence", ""),
            "confidence": getattr(res, "confidence", None),
            "reasoning": getattr(res, "reasoning", ""),
        })

    df = pd.DataFrame(rows)
    df = _add_evidence_match(df)

    cols = [
        "pdf_name","year_pdf","chunk_id","page_number","chunk_text",
        "contaminant","presence",
        "value","statistic","time_basis",
        "evidence","evidence_match","confidence","reasoning",
    ]
    return df.reindex(columns=[c for c in cols if c in df.columns])

## pass 3e tailigns 
def run_tailings_extraction(
    contaminant,
    docs,
    prog,
    *,
    require_presence: bool = False,
    pdf_source_key: str = "source",
    year_key: str = "year",
    default_statistic: str = "unknown",
    default_matrix: str = "unknown",
    default_species_basis: str = "unknown",
) -> pd.DataFrame:
    """
    Run tailings-material extraction and return a tidy DataFrame with evidence_match.

    Uses _add_evidence_match(df).
    """
    rows = []
    for chunk_id, doc in enumerate(docs):
        meta = getattr(doc, "metadata", {}) or {}
        txt  = getattr(doc, "page_content", "") or ""
        page_number = get_doc_page_number(doc)

        try:
            res = call_prog_with_retries(prog, contaminant=contaminant, text=txt)
        except Exception as e:
            rows.append({
                "pdf_name": os.path.basename(meta.get(pdf_source_key, "unknown.pdf")),
                "year_pdf": meta.get(year_key, None),
                "chunk_id": chunk_id,
                "page_number": page_number,
                "chunk_text": txt,

                "contaminant": contaminant,
                "presence": False,
                "matrix": default_matrix,
                "concentrations": "",
                "species_basis": default_species_basis,
                "statistic": "error",
                "time_basis": "",

                "evidence": "",
                "confidence": None,
                "reasoning": f"LLM_call_failed: {type(e).__name__}: {str(e)[:200]}",
            })
            continue


        rows.append({
            "pdf_name": os.path.basename(meta.get(pdf_source_key, "unknown.pdf")),
            "year_pdf": meta.get(year_key, None),
            "chunk_id": chunk_id,
            "page_number": page_number,
            "chunk_text": txt,

            "contaminant": contaminant,
            "presence": bool(getattr(res, "presence", False)),
            "matrix": getattr(res, "matrix", default_matrix),

            # use whichever name your signature returns:
            # if it's "values", keep "values"; if it's "concentrations", keep that.
            "concentrations": getattr(res, "concentrations", getattr(res, "values", "")),

            "species_basis": getattr(res, "species_basis", default_species_basis),
            "statistic": getattr(res, "statistic", default_statistic),
            "time_basis": getattr(res, "time_basis", ""),

            "evidence": getattr(res, "evidence", ""),
            "confidence": getattr(res, "confidence", None),
            "reasoning": getattr(res, "reasoning", ""),
        })

    df = pd.DataFrame(rows)
    df = _add_evidence_match(df)

    cols = [
        "pdf_name","year_pdf","chunk_id","page_number", "chunk_text",
        "contaminant","presence","matrix",
        "concentrations","species_basis","statistic","time_basis",
        "evidence","evidence_match","confidence","reasoning",
    ]
    return df.reindex(columns=[c for c in cols if c in df.columns])
