from pathlib import Path
import re

import pandas as pd
import fitz  # PyMuPDF


# =========================
# HELPERS
# =========================

def parse_pages(x):
    """
    Handles:
    74
    74-77
    74,77,80
    74-77,82
    """
    if pd.isna(x):
        return []

    x = str(x).strip()
    pages = []

    for part in x.split(","):
        part = part.strip()

        if "-" in part:
            a, b = part.split("-", 1)
            try:
                a = int(float(a.strip()))
                b = int(float(b.strip()))
                pages.extend(range(a, b + 1))
            except Exception:
                pass
        else:
            try:
                pages.append(int(float(part)))
            except Exception:
                pass

    return sorted(set(pages))


def clean_filename_text(x):
    x = str(x)
    x = re.sub(r"[^\w]+", "_", x)
    x = re.sub(r"_+", "_", x).strip("_")
    return x or "pdf"


def first_last_pdf_letters(pdf_name):
    stem = Path(str(pdf_name)).stem
    stem = clean_filename_text(stem)
    return stem[:4], stem[-4:]


def get_pdf_path(row, project_root=Path(".").resolve()):
    """
    Uses the path column if it points to a PDF.
    If path is a folder, joins it with pdf_name.
    If still not found, tries relative to project_root.
    """
    pdf_name = str(row["pdf_name"]).strip()
    p = Path(str(row["path"]).strip())

    candidates = []

    # path is full/relative PDF path
    candidates.append(p)

    # path relative to project root
    candidates.append(project_root / p)

    # path is folder + pdf_name
    candidates.append(p / pdf_name)
    candidates.append(project_root / p / pdf_name)

    for c in candidates:
        if c.exists() and c.is_file():
            return c

    print("Could not find PDF for row:")
    print(row.to_dict())
    print("Tried:")
    for c in candidates:
        print("  ", c)

    return None


def fix_encoding(x):
    if pd.isna(x):
        return x

    s = str(x)

    # Try to reverse common PDF mojibake
    if "â" in s or "Â" in s:
        try:
            s = s.encode("cp1252").decode("utf-8")
        except Exception:
            pass

    replacements = {
        "\u00ad": "-",   # soft hyphen
        "‐": "-",       # unicode hyphen
        "–": "-",       # en dash
        "—": "-",       # em dash
        "−": "-",       # minus sign
        "⃰": "*",       # combining star marker
        "Â": "",
    }

    for old, new in replacements.items():
        s = s.replace(old, new)

    s = re.sub(r"\s+", " ", s).strip()
    return s


def clean_df(df):
    df = df.copy()
    df.columns = [fix_encoding(c) for c in df.columns]
    df = df.apply(lambda col: col.map(fix_encoding))
    return df


def extract_tables(page):
    out = []

    try:
        tables = page.find_tables()

        # Important fix:
        # PyMuPDF returns a TableFinder object.
        # We want the actual list of tables.
        if hasattr(tables, "tables"):
            tables = tables.tables

    except Exception:
        return out

    for tab in tables:
        try:
            table_df = tab.to_pandas()
            if table_df is not None and not table_df.empty:
                out.append(clean_df(table_df))
        except Exception:
            pass

    return out


def unique_path(path):
    path = Path(path)
    if not path.exists():
        return path

    i = 2
    while True:
        new_path = path.with_name(f"{path.stem}_dup{i:02d}{path.suffix}")
        if not new_path.exists():
            return new_path
        i += 1


# =========================
# MAIN FUNCTION
# =========================

def extract_tables_from_manifest(
    in_csv,
    out_dir,
    project_root=Path(".").resolve()
):
    """
    Extract tables from a CSV list of PDF pages.

    Required CSV columns:
    pdf_name, path, year, pages

    Optional:
    JF_description
    """

    in_csv = Path(in_csv)
    out_dir = Path(out_dir)
    project_root = Path(project_root)

    out_dir.mkdir(parents=True, exist_ok=True)

    # =========================
    # LOAD MANIFEST
    # =========================

    manifest = pd.read_csv(in_csv)

    required = {"pdf_name", "path", "year", "pages"}
    missing = required - set(manifest.columns)

    if missing:
        raise ValueError(f"Missing required columns in manifest: {missing}")

    print(f"Reading: {in_csv}")
    print(f"Rows: {len(manifest)}")

    # =========================
    # EXTRACT TABLES
    # =========================

    summary_rows = []

    for row_i, row in manifest.iterrows():

        pdf_name = str(row["pdf_name"]).strip()
        year = str(row["year"]).strip()
        pages = parse_pages(row["pages"])

        if not pages:
            print(f"{pdf_name} | no valid pages: {row['pages']}")
            summary_rows.append({
                "pdf_name": pdf_name,
                "pdf_path": "",
                "year": year,
                "manifest_pages": row["pages"],
                "extracted_page": "",
                "table_number_on_page": "",
                "table_csv": "",
                "n_rows": 0,
                "n_cols": 0,
                "note": "no_valid_pages",
                "JF_description": row.get("JF_description", ""),
            })
            continue

        pdf_path = get_pdf_path(row, project_root=project_root)

        if pdf_path is None:
            summary_rows.append({
                "pdf_name": pdf_name,
                "pdf_path": "",
                "year": year,
                "manifest_pages": row["pages"],
                "extracted_page": "",
                "table_number_on_page": "",
                "table_csv": "",
                "n_rows": 0,
                "n_cols": 0,
                "note": "pdf_not_found",
                "JF_description": row.get("JF_description", ""),
            })
            continue

        first4, last4 = first_last_pdf_letters(pdf_name)

        try:
            doc = fitz.open(pdf_path)
        except Exception as e:
            print(f"Could not open {pdf_path}: {e}")
            continue

        for page_num in pages:
            if page_num < 1 or page_num > len(doc):
                print(f"Skipping invalid page {page_num} for {pdf_name}")
                continue

            page = doc[page_num - 1]

            base = f"{year}_{first4}_{last4}_p{page_num:04d}"

            tables = extract_tables(page)

            if not tables:
                summary_rows.append({
                    "pdf_name": pdf_name,
                    "pdf_path": str(pdf_path),
                    "year": year,
                    "manifest_pages": row["pages"],
                    "extracted_page": page_num,
                    "table_number_on_page": "",
                    "table_csv": "",
                    "n_rows": 0,
                    "n_cols": 0,
                    "note": "no_table_detected",
                    "JF_description": row.get("JF_description", ""),
                })
                print(f"{pdf_name} | page {page_num} | no table detected")
                continue

            for table_i, table_df in enumerate(tables, start=1):
                table_csv = out_dir / f"{base}_t{table_i:02d}.csv"
                table_csv = unique_path(table_csv)

                table_df.to_csv(table_csv, index=False)

                summary_rows.append({
                    "pdf_name": pdf_name,
                    "pdf_path": str(pdf_path),
                    "year": year,
                    "manifest_pages": row["pages"],
                    "extracted_page": page_num,
                    "table_number_on_page": table_i,
                    "table_csv": str(table_csv),
                    "n_rows": len(table_df),
                    "n_cols": len(table_df.columns),
                    "note": "table_detected_cleaned",
                    "JF_description": row.get("JF_description", ""),
                })

            print(f"{pdf_name} | page {page_num} | tables: {len(tables)}")

        doc.close()

    # =========================
    # SAVE SUMMARY
    # =========================

    summary = pd.DataFrame(summary_rows)

    if not summary.empty:
        summary = clean_df(summary)

    summary_csv = out_dir / "extracted_tables_summary.csv"
    summary.to_csv(summary_csv, index=False)

    print()
    print("Done.")
    print(f"Summary CSV: {summary_csv}")
    print(f"Output folder: {out_dir}")

    return summary