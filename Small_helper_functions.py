import os, hashlib, json, ast
import pandas as pd
from evidence_check import evidence_matches

def dedupe_docs(docs):
    """Exact-text dedupe within each PDF (keeps first occurrence)."""
    seen = set()
    out = []
    for d in docs:
        pdf = os.path.basename(d.metadata.get("source", "unknown.pdf"))
        text_norm = " ".join((d.page_content or "").split())
        h = hashlib.md5(text_norm.encode("utf-8")).hexdigest()
        key = (pdf, h)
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

## Functions to create dfs in the different passes
def make_process_df_second_pass(
    docs,
    proc_prog,
    contaminant
):
    """
    As close as possible to your original 'mo_process_df' construction:
    - loops over enumerate(docs)
    - calls proc_prog(contaminant=..., text=txt)
    - parses res.details_json with loads_array_robust
    - builds location_or_process = location + " | " + associated_process
    - returns df with exact cols
    """

    # expected output columns (include year_pdf + chunk_id)
    cols = ["pdf_name","year_pdf","chunk_id","location_or_process","concern_type",
            "limit_exceeded","concentration","mitigation_methods","evidence","context","confidence"]

    dfs = []

    for chunk_id, doc in enumerate(docs):
        dd = dict(doc)

        meta = dd.get("metadata", {}) or {}
        source = meta.get("source", "unknown.pdf")
        pdf_name = os.path.basename(source)
        year = meta.get("year", None)

        txt = dd.get("page_content", "") or ""

        res = proc_prog(contaminant=contaminant, text=txt)

        rows = loads_array_robust(getattr(res, "details_json", None), default=[])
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

        # drop rows with neither location nor process
        df = df[df["location_or_process"].str.strip() != ""]

        # add identifiers like your other script
        df.insert(0, "pdf_name", pdf_name)
        df.insert(1, "year_pdf", year)
        df.insert(2, "chunk_id", chunk_id)

        # keep only desired columns (and avoid crashes if missing)
        for c in cols:
            if c not in df.columns:
                df[c] = None

        dfs.append(df[cols])

    process_df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(columns=cols)
    return process_df

## Pass 3

def _add_evidence_match(df: pd.DataFrame) -> pd.DataFrame:
    """Add evidence_match column using evidence_matches(chunk_text, evidence)."""
    if df.empty:
        df["evidence_match"] = pd.Series(dtype=bool)
        return df

    # only score non-empty evidence
    mask = (
        df["evidence"].notna()
        & df["evidence"].astype(str).str.strip().ne("")
        & df["evidence"].astype(str).str.lower().ne("nan")
        & df["chunk_text"].notna()
        & df["chunk_text"].astype(str).str.strip().ne("")
    )

    df["evidence_match"] = False
    df.loc[mask, "evidence_match"] = [
        evidence_matches(t, e)
        for t, e in zip(df.loc[mask, "chunk_text"], df.loc[mask, "evidence"])
    ]
    return df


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

        res = prog(contaminant=contaminant, text=txt)

        if require_presence and not getattr(res, "presence", False):
            continue

        rows.append({
            "pdf_name": os.path.basename(meta.get(pdf_source_key, "unknown.pdf")),
            "year_pdf": meta.get(year_key, None),
            "chunk_id": chunk_id,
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
        "pdf_name","year_pdf","chunk_id","chunk_text",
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

        res = prog(contaminant=contaminant, text=txt)

        if require_presence and not getattr(res, "presence", False):
            continue

        rows.append({
            "pdf_name": os.path.basename(meta.get(pdf_source_key, "unknown.pdf")),
            "year_pdf": meta.get(year_key, None),
            "chunk_id": chunk_id,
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
        "pdf_name","year_pdf","chunk_id","chunk_text",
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

        res = prog(contaminant=contaminant, text=txt)

        if require_presence and not getattr(res, "presence", False):
            continue

        rows.append({
            "pdf_name": os.path.basename(meta.get(pdf_source_key, "unknown.pdf")),
            "year_pdf": meta.get(year_key, None),
            "chunk_id": chunk_id,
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
        "pdf_name","year_pdf","chunk_id","chunk_text",
        "contaminant","presence","matrix",
        "concentrations","species_basis","statistic","time_basis",
        "evidence","evidence_match","confidence","reasoning",
    ]
    return df.reindex(columns=[c for c in cols if c in df.columns])