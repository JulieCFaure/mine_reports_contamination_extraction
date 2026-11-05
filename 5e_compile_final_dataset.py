#!/usr/bin/env python3
"""Compile current batch predictions into map tables and a full occurrence table.

Uses the original metadata selection and map aggregation rules.
All original Pass 2 columns are retained. Does not run any LLM calls.
Overwrites the four output CSVs in outputs/compiled_pass2_outputs.
"""
from pathlib import Path
import re
import unicodedata
import pandas as pd


# ==================================================
# Paths
# ==================================================

REPO = Path("/home/EAWAG/faurejul/GWF_NLP_Code")
FAISS_ROOT = REPO / "faiss_indexes"

SP_DIRS = [REPO / "Data" / "S_and_P_data", REPO / "S_and_P_data",
           REPO / "Data" / "S_P_data"]

def find_input(filename):
    matches = [folder / filename for folder in SP_DIRS
               if (folder / filename).is_file()]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one {filename} in {SP_DIRS}; found {matches}. "
            "Set its path explicitly at the top of this script."
        )
    return matches[0]

MINE_LIST_CSV = find_input("S_and_P_join_reviewed.csv")
SP_FULL_CSV = find_input("MiningAssetsFull.csv")

PASS1_ROOT = REPO / "outputs" / "pass1_batch"
PASS2_ROOT = REPO / "outputs" / "pass2_batch"

OUT_DIR = REPO / "outputs" / "compiled_pass2_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_MINE_SUMMARY = OUT_DIR / "mine_summary_for_map.csv"
OUT_TRENDS = OUT_DIR / "annual_trends_for_map.csv"
OUT_OCCURRENCES = OUT_DIR / "contamination_occurrences_for_map.csv"
OUT_FULL = OUT_DIR / "contamination_occurrences.csv"


# ==================================================
# Helpers
# ==================================================

# Edit this dictionary to group additional equivalent contaminant names.
# Keys and values should be lowercase, with no surrounding punctuation.
# These mappings affect contaminant names only, never Pass 2 classifications.
CONTAMINANT_ALIASES = {
    "cyanides": "cyanide",
    "sulphates": "sulphate",
    "sulphides": "sulphide",
    "nitrates": "nitrate",
    "nitrites": "nitrite",
    "phosphates": "phosphate",
    "born": "boron",
    "mercry": "mercury",
    "zink": "zinc",
    "phosphorous": "phosphorus",
    "selenium)": "selenium",
    "selenium -": "selenium",
    "biological oxygen demand": "biochemical oxygen demand",
    "bod": "biochemical oxygen demand",
    "chlorophyll-a": "chlorophyll a",
    "conductivity": "specific conductivity",
    "electrical conductivity": "specific conductivity",
    "ec": "specific conductivity",
    "chromium hexavalent": "hexavalent chromium",
    "chromium vi": "hexavalent chromium",
    "methyl mercury": "methylmercury",
    "methyl-mercury": "methylmercury",
    "methymercury": "methylmercury",
    "water hardness": "hardness",
    "ammonia nitrogen": "ammonia as nitrogen",
    "ammonia-n": "ammonia as nitrogen",
    "nitrate as n": "nitrate as nitrogen",
    "nitrate nitrogen": "nitrate as nitrogen",
    "nitrate- n": "nitrate as nitrogen",
    "nitrate-n": "nitrate as nitrogen",
    "nitrate-nitrogen": "nitrate as nitrogen",
    "nitrite nitrogen": "nitrite as nitrogen",
    "nitrite-n": "nitrite as nitrogen",
    "nitrate + nitrite": "nitrate plus nitrite",
    "nitrate+nitrite": "nitrate plus nitrite",
    "nitrate and nitrite": "nitrate plus nitrite",
    "nitrite and nitrate": "nitrate plus nitrite",
    "nitrite plus nitrate": "nitrate plus nitrite",
    "nitrite/nitrate": "nitrate plus nitrite",
    "nitrate/nitrite": "nitrate plus nitrite",
    "no2+no3": "nitrate plus nitrite",
    "no3+no2": "nitrate plus nitrite",
    "nitrogen-species": "nitrogen species",
    "ortho phosphate": "orthophosphate",
    "ortho-phosphate": "orthophosphate",
    "cn-wad": "weak acid dissociable cyanide",
    "cnwad": "weak acid dissociable cyanide",
    "cyanide-wad": "weak acid dissociable cyanide",
    "wad cyanide": "weak acid dissociable cyanide",
    "wad-cyanide": "weak acid dissociable cyanide",
    "weak acid-dissociable cyanide": "weak acid dissociable cyanide",
    "weak-acid-dissociable cyanide": "weak acid dissociable cyanide",
    "sulphide sulphur": "sulphide as sulphur",
    "sulphide-sulphur": "sulphide as sulphur",
    "un-ionized sulphide": "unionized sulphide",
    "petroleum hydrocarbon": "petroleum hydrocarbons",
    "extractable petroleum hydrocarbon": "extractable petroleum hydrocarbons",
    "extractable hydrocarbons": "extractable petroleum hydrocarbons",
    "light extractable hydrocarbons": "light extractable petroleum hydrocarbons",
    "light extractable petroleum hydrocarbon": "light extractable petroleum hydrocarbons",
    "heavy extractable hydrocarbons": "heavy extractable petroleum hydrocarbons",
    "pah": "polycyclic aromatic hydrocarbons",
    "pahs": "polycyclic aromatic hydrocarbons",
    "polyaromatic hydrocarbons": "polycyclic aromatic hydrocarbons",
    "vocs": "volatile organic compounds",
    "particulate matter 10": "pm10",
    "particulate matter 10 micrometers": "pm10",
    "particulate matter pm10": "pm10",
    "particulate matter 2.5": "pm2.5",
    "particulate matter pm2.5": "pm2.5",
    "particulate matter less than 2.5 μm diameter": "pm2.5",
    "particulate matter less than 2.5 um diameter": "pm2.5",
    "chrysotile fibres": "chrysotile fibre",
    "chrysotile fibers": "chrysotile fibre",
    "dusts": "dust",
    "dust fall": "dustfall",
    "fixed dust fall": "fixed dustfall",
    "suspended solid": "suspended solids",
    "suspended particulates": "suspended particulate",
    "acid-soluble sulphate sulphur": "acid-soluble sulphate-sulphur",
    "dust fallout": "dustfall",
    "dustfall deposition": "dustfall",
    "fine particulate": "fine particulate matter",
    "inorganic dustfall particulate matter": "dustfall inorganic particulate",
    "inorganic particulate dustfall": "dustfall inorganic particulate",
}

# These labels need source-text review; retain them, do not drop or guess.
REVIEW_CONTAMINANTS = {
    "bottles", "filters", "preservative", "distilled deionized water",
    "conifer needles", "insects", "oxeye daisy", "pollen", "milestone",
    "ci", "coi", "copc", "d-al", "edc-d", "ht2", "mc-tp", "mo-d",
    "msp-d", "mw3", "partisol", "poc", "pocs", "popc", "popcs",
    "sh", "sk", "spo", "t-ai", "teh", "tp4", "vhw", "wad",
    "solids", "oxygen", "organic carbon", "water-available cyanide",
    "light evaporated petroleum hydrocarbons", "low-extraction petroleum hydrocarbons",
    "lithium manganese", "quinolone", "orthophosphorus", "specific conductance",
}

def clean(x):
    if pd.isna(x):
        return ""
    x = str(x).strip()
    if x.lower() in ["nan", "none", "null"]:
        return ""
    if x in ["#N/A", "N/A", "n/a"]:
        return ""
    return x


def norm(x):
    return clean(x).lower()


def clean_contaminant(x): #this is a bit more aggressive than the one in 4b_batch_consolidate_contaminants_names.py so we have a coean final dataset.
    """Normalize names; retain original source values in the compiled table."""
    x = unicodedata.normalize("NFKC", clean(x)).lower()
    x = re.sub(r"[‐‑‒–—−]", "-", x)
    x = re.sub(r"\s*\([^)]*\)", "", x)
    # Keep the user's existing rule: remove total/dissolved from names.
    x = re.sub(r"\b(?:dissolved|total)\b", "", x)
    for old, new in [
        ("sulfate", "sulphate"), ("sulfide", "sulphide"),
        ("sulfur", "sulphur"), ("aluminum", "aluminium"),
        ("cyano bacteria", "cyanobacteria"),
        ("e. coli", "escherichia coli"), ("e coli", "escherichia coli"),
        ("naphtalene", "naphthalene"),
        ("napthalene", "naphthalene"),
        ("methl", "methyl"),
        ("metals", "metal"),
        ("tss", "suspended solids"),

    ]:
        x = x.replace(old, new)
    x = re.sub(r"\s+", " ", x).strip()
    x = re.sub(r"[\s,;:]+$", "", x).strip()
    # Follow aliases to a final label, and reject accidental alias cycles.
    seen = set()
    while x in CONTAMINANT_ALIASES:
        target = CONTAMINANT_ALIASES[x]
        if target == x:
            break
        if x in seen:
            raise ValueError(f"Cycle in CONTAMINANT_ALIASES involving {x!r}")
        seen.add(x)
        x = target
    return x


def pick_col(df, candidates):
    lookup = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        key = str(cand).strip().lower()
        if key in lookup:
            return lookup[key]
    return None


def find_cols(df, candidates):
    lookup = {str(c).strip().lower(): c for c in df.columns}
    out = []
    for cand in candidates:
        key = str(cand).strip().lower()
        if key in lookup and lookup[key] not in out:
            out.append(lookup[key])
    return out


def combine(values, sep="; "):
    vals = [clean(v) for v in values]
    vals = [v for v in vals if v]

    out = []
    seen = set()
    for v in vals:
        if v not in seen:
            out.append(v)
            seen.add(v)

    return sep.join(out)


def get(row, col):
    if row is None or col is None:
        return ""
    return clean(row.get(col, ""))


def extract_year(x):
    x = clean(x)
    if not x:
        return None

    m = re.search(r"\b(19\d{2}|20\d{2})\b", x)
    if not m:
        return None

    y = int(m.group(1))
    if 1980 <= y <= 2035:
        return y

    return None


def row_year(row):
    for col in [
        "year_clean",
        "year_of_concern",
        "year",
        "Year",
        "report_year",
        "pdf_name",
        "date_details",
        "text",
        "evidence",
    ]:
        if col in row.index:
            y = extract_year(row[col])
            if y is not None:
                return y

    return None


def year_range(df):
    years = []

    for _, row in df.iterrows():
        y = row_year(row)
        if y is not None:
            years.append(y)

    if not years:
        return "", ""

    return min(years), max(years)


def top_values(df, col, n=5):
    if col not in df.columns:
        return ""

    s = df[col].fillna("").astype(str).str.strip()
    s = s[s.ne("")]

    bad = {
        "unknown / needs rag",
        "unknown",
        "not applicable",
        "nan",
        "none",
    }

    s = s[~s.str.lower().isin(bad)]

    if s.empty:
        return ""

    vc = s.value_counts().head(n)
    return "; ".join(f"{k} ({int(v)})" for k, v in vc.items())


def valid_label(x):
    x = norm(x)
    return x not in [
        "",
        "unknown",
        "unknown / needs rag",
        "not applicable",
        "nan",
        "none",
    ]


def primary_commodity(row):
    for col in ["sp_primary_commodity", "commodities"]:
        if col in row.index:
            val = clean(row[col])
            if val:
                return re.split(r"[;,]", val)[0].strip().lower()
    return ""


def operation_years(start, closure, projected_start="", projected_closure=""):
    start = clean(start)
    closure = clean(closure)
    projected_start = clean(projected_start)
    projected_closure = clean(projected_closure)

    sy = extract_year(start)
    cy = extract_year(closure)

    if start and closure:
        if sy is not None and cy is not None and cy < sy:
            return f"{start}–present/unknown"
        return f"{start}–{closure}"

    if start:
        return f"{start}–present/unknown"

    if projected_start and projected_closure:
        return f"projected {projected_start}–{projected_closure}"

    if projected_start:
        return f"projected start {projected_start}"

    return ""


def short_summary(row, cols):
    pieces = [get(row, c) for c in cols]
    txt = combine(pieces, sep=" ")

    if len(txt) > 800:
        txt = txt[:800] + "..."

    return txt


def make_trends(df, mine_id, mine_name, source):
    if df is None or df.empty:
        return pd.DataFrame()

    df = df.copy()

    contaminant_col = pick_col(df, ["contaminant_clean", "contaminant", "contaminant_name"])
    concern_col = pick_col(df, ["concern_type_clean", "concern_type", "concern"])

    df["contaminant_for_trend"] = df[contaminant_col].map(clean_contaminant) if contaminant_col else ""
    df["concern_for_trend"] = df[concern_col].map(norm) if concern_col else ""

    df["year"] = [row_year(row) for _, row in df.iterrows()]
    df = df[df["year"].notna()].copy()

    if df.empty:
        return pd.DataFrame()

    df["year"] = df["year"].astype(int)

    df["is_exceedance"] = df["concern_for_trend"].str.contains("exceedance", na=False)
    df["is_increasing_trend"] = df["concern_for_trend"].str.contains("increasing", na=False)
    df["is_decreasing_trend"] = df["concern_for_trend"].str.contains("decreasing", na=False)
    df["is_elevated"] = df["concern_for_trend"].str.contains("elevated", na=False)
    df["is_data_quality"] = (
        df["concern_for_trend"].str.contains("data-quality", na=False)
        | df["concern_for_trend"].str.contains("data quality", na=False)
    )

    out = (
        df.groupby("year")
        .agg(
            n_records=("year", "count"),
            n_unique_contaminants=("contaminant_for_trend", lambda x: x[x.ne("")].nunique()),
            n_exceedance=("is_exceedance", "sum"),
            n_increasing_trend=("is_increasing_trend", "sum"),
            n_decreasing_trend=("is_decreasing_trend", "sum"),
            n_elevated=("is_elevated", "sum"),
            n_data_quality=("is_data_quality", "sum"),
        )
        .reset_index()
        .sort_values("year")
    )

    out.insert(0, "mine_name", mine_name)
    out.insert(0, "mine_id", mine_id)
    out["trend_source"] = source

    return out

def count_indexed_pdf_pages(mine_id):
    """
    Count unique PDF pages represented in the FAISS index for one mine.
    This does not open PDFs. It only reads FAISS/LangChain metadata.
    """

    import pickle

    index_dir = FAISS_ROOT / f"faiss_{mine_id}_index"
    pkl_path = index_dir / "index.pkl"

    if not pkl_path.exists():
        return ""

    try:
        with open(pkl_path, "rb") as f:
            obj = pickle.load(f)
    except Exception as exc:
        print(f"WARNING: could not read index metadata for {mine_id}: {exc}")
        return ""

    # LangChain FAISS usually saves: (docstore, index_to_docstore_id)
    if isinstance(obj, tuple) and len(obj) >= 2:
        docstore = obj[0]
    else:
        docstore = obj

    # Most LangChain docstores have ._dict
    docs = getattr(docstore, "_dict", None)

    if docs is None:
        return ""

    pages = set()

    page_keys = [
        "page",
        "page_num",
        "page_number",
        "source_page",
        "pdf_page",
    ]

    pdf_keys = [
        "pdf_name",
        "source",
        "file_name",
        "filename",
    ]

    for _, doc in docs.items():
        meta = getattr(doc, "metadata", {}) or {}

        pdf_name = ""
        page_num = ""

        for k in pdf_keys:
            if k in meta and meta[k] not in [None, ""]:
                pdf_name = str(meta[k]).split("/")[-1]
                break

        for k in page_keys:
            if k in meta and meta[k] not in [None, ""]:
                page_num = str(meta[k])
                break

        if pdf_name and page_num:
            pages.add((pdf_name, page_num))

    return len(pages)
# ==================================================
# 1. Load final mine list
# ==================================================

print("Loading final mine list...")

meta_raw = pd.read_csv(MINE_LIST_CSV, dtype=str).fillna("")

id_col = pick_col(meta_raw, ["ID", "mine_id", "Mine ID"])
name_col = pick_col(meta_raw, ["JF_Name", "Name", "Mine name", "mine_name"])
property_col = pick_col(meta_raw, ["JF_S_P_Property_ID", "Property_ID", "Property ID", "property_id"])
local_col = pick_col(meta_raw, ["JF_S_P_LocalID", "LocalID", "local_id", "Local ID"])
# Accept the new selection header and the legacy header in existing mine lists.
extracted_col = pick_col(meta_raw, ["Include_in_final_dataset", "Extracted_for_practicum"])

if id_col is None:
    raise ValueError("Could not find mine ID column.")

if property_col is None:
    raise ValueError("Could not find JF_S_P_Property_ID column.")

meta_raw["mine_id"] = meta_raw[id_col].map(clean)
meta_raw = meta_raw[meta_raw["mine_id"].ne("")].copy()

if extracted_col:
    meta_raw = meta_raw[meta_raw[extracted_col].astype(str).str.strip().eq("1")].copy()

meta_raw = meta_raw.drop_duplicates(subset=["mine_id"], keep="first").copy()

meta = pd.DataFrame({
    "mine_id": meta_raw["mine_id"],
    "mine_name": meta_raw[name_col].map(clean) if name_col else "",
    "sp_property_id": meta_raw[property_col].map(clean),
    "sp_local_id": meta_raw[local_col].map(clean) if local_col else "",
})

# Keep reviewed fallback fields internal; do not add output columns.
fallback_lookup = meta_raw.set_index("mine_id").to_dict("index")

def apply_reviewed_fallback(d, fallback):
    """Fill generic metadata only when no S&P property ID was assigned."""
    if clean(d["sp_property_id"]) not in ("", "?"):
        return
    lat = clean(fallback.get("approx_latitude", ""))
    lon = clean(fallback.get("approx_longitude", ""))
    if bool(lat) != bool(lon):
        raise ValueError(f"{d['mine_name']}: supply both fallback coordinates or neither.")
    if lat and lon:
        try:
            lat_num, lon_num = float(lat), float(lon)
        except ValueError as exc:
            raise ValueError(f"{d['mine_name']}: coordinates must be decimal numbers.") from exc
        if not (-90 <= lat_num <= 90 and -180 <= lon_num <= 180):
            raise ValueError(f"{d['mine_name']}: invalid fallback coordinates.")
        d["latitude"], d["longitude"] = lat, lon
    d["commodities"] = clean(fallback.get("web_commodities", ""))
    # Do not label web metadata as S&P data or infer a primary commodity
    # from the order of a list of web commodities.
    if lat or d["commodities"]:
        print(f"  Reviewed web fallback: {d['mine_name']}")


# ==================================================
# 2. Join S&P metadata by Property ID
# ==================================================

print("Joining S&P metadata by Property ID...")

sp = pd.read_csv(SP_FULL_CSV, dtype=str).fillna("")

sp_property_cols = find_cols(
    sp,
    [
        "Property ID ",
        "Property ID",
        "Property_ID",
        "PropertyID",
        "property_id",
        "PROPERTY_ID",
        "Property ID .1",
    ],
)

lat_col = pick_col(sp, ["Latitude (degrees)", "Latitude", "lat"])
lon_col = pick_col(sp, ["Longitude (degrees)", "Longitude", "lon", "long"])

property_name_col = pick_col(sp, ["Property Name", "Property Name ", "Property Name .1"])
primary_commodity_col = pick_col(sp, ["Primary Commodity", "Primary Commodity ", "Primary Commodity .1"])
commodity_list_col = pick_col(sp, ["List of Commodities", "List of Commodities "])
development_col = pick_col(sp, ["Development Stage", "Development Stage "])
status_col = pick_col(sp, ["Activity Status", "Activity Status "])
operator_col = pick_col(sp, ["Operator Common Name", "Operator Name", "Operator Common Name ", "Operator Name "])
owner_col = pick_col(sp, ["Owner Common Name", "Owner Name", "List of Owners", "Owner Common Name ", "Owner Name "])
mine_type1_col = pick_col(sp, ["Mine Type 1", "Mine Type 1 "])
mine_type2_col = pick_col(sp, ["Mine Type 2", "Mine Type 2 "])
mine_type3_col = pick_col(sp, ["Mine Type 3", "Mine Type 3 "])
province_col = pick_col(sp, ["State/Province", "State/Province ", "Province"])
country_col = pick_col(sp, ["Country / Region Name", "Country / Region Name ", "Country"])

actual_start_col = pick_col(sp, ["Actual Start Up Year", "Actual Start Up Year "])
actual_closure_col = pick_col(sp, ["Actual Closure Year", "Actual Closure Year "])
projected_start_col = pick_col(sp, ["Projected Start Up Year", "Projected Start Up Year "])
projected_closure_col = pick_col(sp, ["Projected Closure Year", "Projected Closure Year "])

location_comments_col = pick_col(sp, ["Location Comments", "Location Comments "])
general_comments_col = pick_col(sp, ["General Comments", "General Comments "])
environmental_comments_col = pick_col(sp, ["Environmental Comments", "Environmental Comments "])
work_history_col = pick_col(sp, ["Full Work History", "Full Work History "])

print("  Property ID columns:", sp_property_cols)
print("  Latitude column:", lat_col)
print("  Longitude column:", lon_col)

sp_lookup = {}

for _, row in sp.iterrows():
    for c in sp_property_cols:
        key = clean(row.get(c, ""))
        if key and key not in sp_lookup:
            sp_lookup[key] = row

rows = []

for _, row in meta.iterrows():
    sp_id = clean(row["sp_property_id"])
    sp_match = sp_lookup.get(sp_id)

    d = row.to_dict()
    d["sp_match_status"] = "matched_on_property_id" if sp_match is not None else "not_matched"

    d["sp_property_name"] = get(sp_match, property_name_col)
    d["latitude"] = get(sp_match, lat_col)
    d["longitude"] = get(sp_match, lon_col)

    d["sp_primary_commodity"] = get(sp_match, primary_commodity_col)
    d["sp_list_commodities"] = get(sp_match, commodity_list_col)
    d["commodities"] = combine([d["sp_list_commodities"], d["sp_primary_commodity"]])

    d["sp_activity_status"] = get(sp_match, status_col)
    d["sp_development_stage"] = get(sp_match, development_col)
    d["operation_status"] = combine([d["sp_activity_status"], d["sp_development_stage"]])

    d["sp_operator"] = get(sp_match, operator_col)
    d["sp_owner"] = get(sp_match, owner_col)
    d["operator_or_owner"] = combine([d["sp_operator"], d["sp_owner"]])

    d["sp_mine_type"] = combine([
        get(sp_match, mine_type1_col),
        get(sp_match, mine_type2_col),
        get(sp_match, mine_type3_col),
    ])

    d["sp_province"] = get(sp_match, province_col)
    d["sp_country"] = get(sp_match, country_col)

    d["operation_years"] = operation_years(
        get(sp_match, actual_start_col),
        get(sp_match, actual_closure_col),
        get(sp_match, projected_start_col),
        get(sp_match, projected_closure_col),
    )

    d["mine_summary"] = short_summary(
        sp_match,
        [location_comments_col, general_comments_col, environmental_comments_col, work_history_col],
    )

    if not clean(d["mine_name"]):
        d["mine_name"] = d["sp_property_name"]

    d["primary_commodity_clean"] = primary_commodity(pd.Series(d))

    apply_reviewed_fallback(d, fallback_lookup.get(row["mine_id"], {}))
    if sp_id and sp_id != "?" and sp_match is None:
        print(f"WARNING: {d['mine_name']}: S&P ID {sp_id} not in MiningAssetsFull.csv.")

    rows.append(d)

mine_metadata = pd.DataFrame(rows)


# ==================================================
# 3. Add Pass1 / Pass2 summaries
# ==================================================

print("Adding Pass1 and Pass2 summaries...")

summary_rows = []
pass1_trends = []

for _, row in mine_metadata.iterrows():
    mid = row["mine_id"]
    name = row["mine_name"]

    p1 = PASS1_ROOT / mid / "pass1_gptoss6" / "pass1_consolidated_results.csv"
    p2 = PASS2_ROOT / mid / "pass2_results_afterRAG.csv"

    d = {
        "mine_id": mid,
        "has_pass1": 0,
        "n_pass1_records": 0,
        "n_pass1_pdfs": 0,
        "n_indexed_pdf_pages": count_indexed_pdf_pages(mid),
        "first_year_pass1": "",
        "last_year_pass1": "",
        "top_contaminants_pass1": "",
        "top_concern_types_pass1": "",
        "has_pass2_rag": 0,
        "n_pass2_records": 0,
    }

    if p1.exists():
        df1 = pd.read_csv(p1, dtype=str).fillna("")
        y1, y2 = year_range(df1)

        d["has_pass1"] = 1
        d["n_pass1_records"] = len(df1)
        d["n_pass1_pdfs"] = df1["pdf_name"].nunique() if "pdf_name" in df1.columns else 0
        d["first_year_pass1"] = y1
        d["last_year_pass1"] = y2
        df1_clean = df1.copy()
        if "contaminant" in df1_clean.columns:
            df1_clean["contaminant"] = df1_clean["contaminant"].map(clean_contaminant)
        d["top_contaminants_pass1"] = top_values(df1_clean, "contaminant")
        d["top_concern_types_pass1"] = top_values(df1, "concern_type")

        trend = make_trends(df1, mid, name, "pass1_screening")
        if not trend.empty:
            pass1_trends.append(trend)

    if p2.exists():
        df2 = pd.read_csv(p2, dtype=str).fillna("")
        d["has_pass2_rag"] = 1
        d["n_pass2_records"] = len(df2)

    summary_rows.append(d)

mine_metadata = mine_metadata.merge(pd.DataFrame(summary_rows), on="mine_id", how="left")


# ==================================================
# 4. Build Pass2/RAG occurrences
# ==================================================

print("Building Pass2/RAG occurrence table...")

occ_frames = []
name_audit_frames = []

for _, mine_row in mine_metadata.iterrows():
    mid = mine_row["mine_id"]
    name = mine_row["mine_name"]

    p2 = PASS2_ROOT / mid / "pass2_results_afterRAG.csv"

    if not p2.exists():
        print(f"WARNING: no post-RAG file for {name} ({mid})")
        continue

    df = pd.read_csv(p2, dtype=str).fillna("")
    if df.empty:
        continue

    contaminant_col = pick_col(df, ["contaminant", "contaminant_name", "contaminant_clean"])
    concern_col = pick_col(df, ["concern_type", "concern", "concern_type_clean"])
    env_col = pick_col(df, ["environment_or_facility_location", "environment", "environment_clean"])
    source_col = pick_col(df, ["source_context", "source_context_clean"])
    season_col = pick_col(df, ["seasonality", "seasonality_clean"])
    year_col = pick_col(df, ["year_of_concern", "year", "year_clean"])

    # Important: use df.index so scalar metadata is repeated correctly.
    out = pd.DataFrame(index=df.index)

    out["mine_id"] = mid
    out["mine_name"] = name
    out["commodities"] = mine_row.get("commodities", "")
    out["primary_commodity_clean"] = mine_row.get("primary_commodity_clean", "")
    out["latitude"] = mine_row.get("latitude", "")
    out["longitude"] = mine_row.get("longitude", "")
    out["operation_status"] = mine_row.get("operation_status", "")
    out["operation_years"] = mine_row.get("operation_years", "")
    out["operator_or_owner"] = mine_row.get("operator_or_owner", "")
    out["sp_mine_type"] = mine_row.get("sp_mine_type", "")

    out["contaminant_clean"] = df[contaminant_col].map(clean_contaminant) if contaminant_col else ""
    if contaminant_col:
        audit = pd.DataFrame({"raw_name": df[contaminant_col],
                              "cleaned_name": out["contaminant_clean"]})
        name_audit_frames.append(audit)
    out["concern_type_clean"] = df[concern_col].map(clean) if concern_col else ""
    out["environment_clean"] = df[env_col].map(clean) if env_col else ""
    out["source_context_clean"] = df[source_col].map(clean) if source_col else ""
    out["seasonality_clean"] = df[season_col].map(clean) if season_col else ""
    out["year_clean"] = df[year_col].map(clean) if year_col else ""

    out["pdf_name"] = df["pdf_name"] if "pdf_name" in df.columns else ""
    out["chunk_id"] = df["chunk_id"] if "chunk_id" in df.columns else ""
    out["confidence"] = df["confidence"] if "confidence" in df.columns else ""
    out["evidence"] = df["evidence"] if "evidence" in df.columns else ""

    # Keep legacy map-year logic unchanged while preserving every source column.
    out["year_num"] = [row_year(r) for _, r in out.iterrows()]
    for column in df.columns:
        if column not in out.columns:
            out[column] = df[column]
        elif not out[column].equals(df[column]):
            # Preserve any source value that conflicts with a derived/map column.
            raw_name = "input_" + column
            while raw_name in out.columns or raw_name in df.columns:
                raw_name = "input_" + raw_name
            out[raw_name] = df[column]
    out["input_csv_path"] = str(p2)
    n_blank = int(out["contaminant_clean"].eq("").sum())
    if n_blank:
        print(f"WARNING: {name}: excluding {n_blank} rows with blank contaminant (original map rule).")
    out = out[out["contaminant_clean"].ne("")].copy()

    occ_frames.append(out)

occurrences = pd.concat(occ_frames, ignore_index=True) if occ_frames else pd.DataFrame()

if not occurrences.empty:
    occurrences.insert(0, "occurrence_id", range(1, len(occurrences) + 1))

# Validate categorical labels before building summaries.
allowed = {
    "sample_medium": {
        "water", "sediment", "animal tissue", "vegetation / plant tissue",
        "soil / dust", "solid rock / material", "unknown", "not applicable",
    },
    "environment_clean": {
        "creek or river or lake", "groundwater / monitoring well",
        "seepage", "tailings facility", "waste rock / waste dumps",
        "pit", "permitted discharge site", "broad mine site / plant site",
        "unknown / needs RAG", "not applicable",
    },
    "source_context_clean": {
        "downstream of tailings", "downstream of waste rock",
        "downstream of both tailings and waste rock",
        "downstream of unspecified mine influence",
        "upstream of mine influence / reference site",
        "near mine influence", "away from mine influence",
        "unknown / needs RAG", "not applicable",
    },
    "seasonality_clean": {
        "linked to freshet", "other seasonality", "unknown", "not applicable",
    },
}

if not occurrences.empty:
    for column, classes in allowed.items():
        original = occurrences[column].fillna("").astype(str)
        values = original.str.strip().str.lower()

        if column == "sample_medium":
            values = values.replace({"soil": "soil / dust"})

        unknown = (
            "unknown / needs RAG"
            if column in {"environment_clean", "source_context_clean"}
            else "unknown"
        )

        # Match valid labels regardless of capitalization.
        canonical = {label.lower(): label for label in classes}
        cleaned = values.map(canonical).fillna(unknown)
        cleaned = cleaned.where(values.ne(""), "")

        occurrences[column] = cleaned
        print(f"{column}: {(original != cleaned).sum()} values cleaned")

# ==================================================
# 5. Build mine summary fields for map
# ==================================================

print("Building mine summary for map...")

if occurrences.empty:
    mine_summary = mine_metadata.copy()
else:
    occ_base = (
        occurrences.groupby("mine_id", as_index=False)
        .agg(
            n_occurrences=("occurrence_id", "count"),
            n_unique_contaminants=("contaminant_clean", lambda x: x[x.ne("")].nunique()),
            first_year_occurrence=("year_num", lambda x: int(x.dropna().min()) if x.dropna().shape[0] else ""),
            last_year_occurrence=("year_num", lambda x: int(x.dropna().max()) if x.dropna().shape[0] else ""),
        )
    )

    extra_rows = []

    for mid, g in occurrences.groupby("mine_id"):
        d = {"mine_id": mid}

        d["top_contaminants"] = top_values(g, "contaminant_clean")
        d["top_concern_types"] = top_values(g, "concern_type_clean")
        d["top_environments"] = top_values(g, "environment_clean")
        d["top_source_contexts"] = top_values(g, "source_context_clean")
        d["top_seasonality"] = top_values(g, "seasonality_clean")

        s = g["source_context_clean"].fillna("").astype(str).str.strip()
        s = s[s.map(valid_label)]
        d["dominant_source_context"] = s.value_counts().idxmax() if not s.empty else ""

        pairs = (
            g[["contaminant_clean", "source_context_clean"]]
            .dropna()
            .assign(
                contaminant_clean=lambda x: x["contaminant_clean"].map(clean),
                source_context_clean=lambda x: x["source_context_clean"].map(clean),
            )
        )

        pairs = pairs[
            pairs["contaminant_clean"].map(valid_label)
            & pairs["source_context_clean"].map(valid_label)
        ]

        top_pairs = (
            pairs.groupby(["contaminant_clean", "source_context_clean"])
            .size()
            .sort_values(ascending=False)
            .head(5)
        )

        d["top_contaminant_source_associations"] = "; ".join(
            f"{a} × {b} ({int(v)})" for (a, b), v in top_pairs.items()
        )

        extra_rows.append(d)

    extra_df = pd.DataFrame(extra_rows)

    if extra_df.empty:
        extra_df = pd.DataFrame({"mine_id": occ_base["mine_id"]})

    mine_summary = mine_metadata.merge(
        occ_base.merge(extra_df, on="mine_id", how="left"),
        on="mine_id",
        how="left",
    )

mine_summary["extraction_status"] = mine_summary["has_pass2_rag"].apply(
    lambda x: "Pass2/RAG complete" if str(x).strip() in ["1", "1.0", "True", "true"] else "Pass1 screening only"
)

def get_map_record_count(row):
    if str(row.get("has_pass2_rag", "")).strip() in ["1", "1.0", "True", "true"]:
        return row.get("n_occurrences", "")
    return row.get("n_pass1_records", "")

mine_summary["map_record_count"] = mine_summary.apply(get_map_record_count, axis=1)


# Keep only map-relevant columns.
map_cols = [
    "mine_id",
    "mine_name",
    "sp_property_id",
    "sp_match_status",
    "latitude",
    "longitude",
    "commodities",
    "primary_commodity_clean",
    "sp_primary_commodity",
    "sp_list_commodities",
    "operator_or_owner",
    "operation_status",
    "operation_years",
    "sp_mine_type",
    "sp_province",
    "sp_country",
    "mine_summary",
    "extraction_status",
    "has_pass1",
    "n_pass1_records",
    "n_pass1_pdfs",
    "n_indexed_pdf_pages",
    "first_year_pass1",
    "last_year_pass1",
    "top_contaminants_pass1",
    "top_concern_types_pass1",
    "has_pass2_rag",
    "n_pass2_records",
    "n_occurrences",
    "n_unique_contaminants",
    "first_year_occurrence",
    "last_year_occurrence",
    "top_contaminants",
    "top_concern_types",
    "top_environments",
    "top_source_contexts",
    "dominant_source_context",
    "top_seasonality",
    "top_contaminant_source_associations",
    "map_record_count",
]

map_cols = [c for c in map_cols if c in mine_summary.columns]
mine_summary = mine_summary[map_cols]


# ==================================================
# 6. Build annual trends for map
# ==================================================

print("Building annual trends for map...")

pass1_trends_df = pd.concat(pass1_trends, ignore_index=True) if pass1_trends else pd.DataFrame()

pass2_trends = []

if not occurrences.empty:
    for (mid, name), g in occurrences.groupby(["mine_id", "mine_name"]):
        trend_columns = [c for c in ["contaminant_clean", "concern_type_clean", "year_clean", "pdf_name", "evidence"] if c in g.columns]
        trend = make_trends(g[trend_columns], mid, name, "pass2_rag")
        if not trend.empty:
            pass2_trends.append(trend)

pass2_trends_df = pd.concat(pass2_trends, ignore_index=True) if pass2_trends else pd.DataFrame()

complete_ids = set(
    mine_summary.loc[
        mine_summary["has_pass2_rag"].astype(str).isin(["1", "1.0", "True", "true"]),
        "mine_id",
    ].astype(str)
)

trend_parts = []

# Use Pass2/RAG trends for mines where Pass2/RAG is complete.
if not pass2_trends_df.empty:
    trend_parts.append(pass2_trends_df)

# Use Pass1 trends as fallback for mines without Pass2/RAG yet.
if not pass1_trends_df.empty:
    fallback = pass1_trends_df[~pass1_trends_df["mine_id"].astype(str).isin(complete_ids)].copy()
    if not fallback.empty:
        trend_parts.append(fallback)

annual_trends = pd.concat(trend_parts, ignore_index=True) if trend_parts else pd.DataFrame()


# ==================================================
# 7. Save files
# ==================================================

def preserve_existing_schema(frame, path):
    """Check all column names before overwriting; preserve previous order."""
    if not path.exists():
        print(f"WARNING: no previous {path.name}; cannot verify its old header.")
        return frame
    old_columns = list(pd.read_csv(path, nrows=0).columns)
    added = [c for c in frame.columns if c not in old_columns]
    missing = [c for c in old_columns if c not in frame.columns]
    if added or missing:
        raise ValueError(
            f"Schema differs for {path.name}. Added: {added}; missing: {missing}. "
            "No output CSVs have been overwritten. Check the old header and source files."
        )
    return frame.reindex(columns=old_columns)

# Validate all four outputs before writing any of them.
outputs = [(OUT_MINE_SUMMARY, mine_summary), (OUT_TRENDS, annual_trends),
           (OUT_OCCURRENCES, occurrences), (OUT_FULL, occurrences)]
checked_outputs = [(path, preserve_existing_schema(frame, path))
                   for path, frame in outputs]
for path, frame in checked_outputs:
    frame.to_csv(path, index=False)

# Separate audit file: no added fields in the four compiled tables.
if name_audit_frames:
    audit = (pd.concat(name_audit_frames, ignore_index=True)
             .groupby(["raw_name", "cleaned_name"], dropna=False)
             .size().reset_index(name="n_rows"))
    audit["changed"] = audit["raw_name"] != audit["cleaned_name"]
    audit["review_needed"] = audit["cleaned_name"].isin(REVIEW_CONTAMINANTS)
    audit = audit.sort_values(["review_needed", "n_rows"], ascending=[False, False])
    audit.to_csv(OUT_DIR / "contaminant_name_cleaning_audit.csv", index=False)
    print("Name-cleaning audit:", OUT_DIR / "contaminant_name_cleaning_audit.csv")

print()
print("=" * 80)
print("DONE")
print("=" * 80)
print("Saved:")
print(f"  {OUT_MINE_SUMMARY}")
print(f"  {OUT_TRENDS}")
print(f"  {OUT_OCCURRENCES}")
print(f"  {OUT_FULL}")
print()
print("Counts:")
print(f"  Mines for map: {len(mine_summary)}")
print(f"  Annual trend rows: {len(annual_trends)}")
print(f"  Pass2/RAG occurrence rows: {len(occurrences)}")
print()
print("Pass2/RAG completed mines:")

completed = mine_summary.loc[
    mine_summary["has_pass2_rag"].astype(str).isin(["1", "1.0", "True", "true"]),
    ["mine_id", "mine_name", "n_pass2_records"],
]

if completed.empty:
    print("  None yet.")
else:
    print(completed.to_string(index=False))
print("\nNotes:")
print("Mine coverage follows the reviewed mine list; Cadia must be listed there to be included.")
print("Pass2/RAG complete is a legacy map label meaning output file present, not error-free processing.")
print("RAG status is retained where available; pass2_errors.json is not included in these tables.")
print("year_num and annual trends retain the original fallback-year logic, not strictly report year.")
print("Contaminant names are standardized using clean_contaminant and CONTAMINANT_ALIASES; source names are retained.")
print("Total/dissolved words and parenthetical details are removed from cleaned names; classifications are unchanged.")
print("Name grouping does not deduplicate occurrence rows. No LLM calls are made.")
print("Both occurrence files share newly generated IDs. Replace both together in the app.")
