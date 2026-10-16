from pathlib import Path
import re
import fitz  # PyMuPDF
import pandas as pd
from tqdm import tqdm

# -------------------------
# EDIT ONLY THIS
# -------------------------
PDF_ROOT = Path("./Data/HVC_Reports_all")
OUT = Path("./outputs/table_candidates/candidate_pages_easy.csv")
OUT.parent.mkdir(parents=True, exist_ok=True)

# Very broad on purpose
TARGET_PATTERNS = {
    "tailings": r"\btailings?\b|\btails\b",
    "waste_rock": r"\bwaste\s+rock\b|\bwaste\s+dump\b|\bwaste\s+samples?\b",
    "barrel": r"\bbarrels?\b|\bfield\s+barrels?\b|\bbarrel\s+samples?\b",
    "blast_hole": r"\bblast[-\s]?hole\b|\bchip\s+samples?\b",
    "production_material": r"\bproduction\s+(tailings|waste|rock|material)\b|\brun[-\s]?of[-\s]?mine\b",
    "seepage_leachate": r"\bseepage\b|\bleachate\b|\bseep\b",
    "sediment": r"\bsediments?\b|\bpore\s+water\b",
    "geochem_table": r"\bstrong acid leachable\b|\baqua regia\b|\bABA\b|\bacid[-\s]?base accounting\b|\bXRD\b",
}

HELPER_PATTERNS = {
    "has_units": r"\bmg/kg\b|\bmg/L\b|\bug/L\b|\bµg/L\b|\bppm\b|\b%\b",
    "has_table_words": r"\bTable\b|\bSample ID\b|\bAnalyte\b|\bResult\b|\bMean\b|\bMedian\b|\bAverage\b|\bMinimum\b|\bMaximum\b|\bRange\b",
    "has_metals": r"\barsenic\b|\bcadmium\b|\bcopper\b|\blead\b|\bmercury\b|\bmolybdenum\b|\bselenium\b|\buranium\b|\bzinc\b|\bchromium\b|\bnickel\b",
}

EXCLUSION_HINTS = {
    "maybe_lab_qc": r"\bBlank\b|\bDuplicate\b|\bReference\b|\bSRM\b|\bSpike\b|\bRPD\b|\bREC\s*Limit\b",
    "maybe_soil": r"\bsoil\b|\bexchangeable\b|\bCEC\b|\bcation exchange\b",
    "maybe_foliar_tissue": r"\bfoliar\b|\btissue\b|\bleaf\b|\bleaves\b|\bneedle\b|\bvegetation\b|\bplant\b",
    "maybe_guideline_or_permit": r"\bpermit limit\b|\bpermitted limit\b|\bguideline\b|\bBC WQG\b",
}

def hits(text, patterns):
    found = []
    for name, pat in patterns.items():
        if re.search(pat, text, flags=re.IGNORECASE):
            found.append(name)
    return found

def clean_snippet(text, n=1200):
    text = re.sub(r"\s+", " ", text).strip()
    return text[:n]

def find_table_title(text):
    m = re.search(r"\bTable\s+[A-Za-z0-9.\-]+[:.\-\s]+[^\n]{0,180}", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", m.group(0)).strip() if m else ""

rows = []

pdfs = sorted(PDF_ROOT.rglob("*.pdf"))
print(f"Found {len(pdfs)} PDFs")

for pdf_path in tqdm(pdfs):
    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        print(f"Could not open {pdf_path}: {e}")
        continue

    page_texts = []
    matched_pages = set()

    # First pass: find matching pages
    for i in range(len(doc)):
        text = doc[i].get_text("text", sort=True)
        page_texts.append(text)

        target_hits = hits(text, TARGET_PATTERNS)

        # Keep page if it has any broad target word
        if target_hits:
            matched_pages.add(i)

    # Add page before and after each match, because tables often span pages
    candidate_pages = set()
    for i in matched_pages:
        for j in [i - 1, i, i + 1]:
            if 0 <= j < len(doc):
                candidate_pages.add(j)

    # Save candidate pages
    for i in sorted(candidate_pages):
        text = page_texts[i]

        target_hits = hits(text, TARGET_PATTERNS)
        helper_hits = hits(text, HELPER_PATTERNS)
        exclusion_hits = hits(text, EXCLUSION_HINTS)

        rows.append({
            "pdf_name": pdf_path.name,
            "pdf_path": str(pdf_path),
            "page_number": i + 1,
            "is_direct_match": i in matched_pages,
            "target_hits": "; ".join(target_hits),
            "helper_hits": "; ".join(helper_hits),
            "exclusion_hints": "; ".join(exclusion_hits),
            "table_title_guess": find_table_title(text),
            "text_snippet": clean_snippet(text),
        })

df = pd.DataFrame(rows)

df = df.sort_values(["pdf_name", "page_number"])

df.to_csv(OUT, index=False)
print(f"Saved {len(df)} candidate pages to:")
print(OUT)