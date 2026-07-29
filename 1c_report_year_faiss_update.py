# update_faiss_year_metadata.py
"""
Patch FAISS metadata years after moving PDFs from "other" folders into year folders.

This updates metadata inside:
  faiss_indexes/faiss_<mine_id>_index/index.pkl
or:
  faiss_indexes_NEW/faiss_<mine_id>_index/index.pkl

It does NOT rebuild embeddings.
It creates a backup before writing.

Dry run one mine:
  python update_faiss_year_metadata.py --mine-id 5fa... --faiss-root faiss_indexes_NEW

Apply one mine:
  python update_faiss_year_metadata.py --mine-id 5fa... --faiss-root faiss_indexes_NEW --apply
"""

from pathlib import Path
from datetime import datetime
import argparse
import pickle
import shutil
import re
import csv
import pandas as pd


# ============================================================
# Paths
# ============================================================

ROOT = Path("/home/EAWAG/faurejul/GWF_NLP_Code")
DATA_ROOT = ROOT / "Data" / "BC_Mines"

DEFAULT_FAISS_ROOTS = [
    ROOT / "faiss_indexes",
    ROOT / "faiss_indexes_NEW",
]

OUT_AUDIT = ROOT / "outputs" / "faiss_year_metadata_patch_audit.csv"


# ============================================================
# Metadata keys
# ============================================================

YEAR_KEYS = [
    "year_pdf",
    "pdf_year",
    "report_year",
    "year",
    "document_year",
]

PDF_KEYS = [
    "pdf_name",
    "filename",
    "file_name",
    "source",
    "file_path",
    "filepath",
    "path",
    "pdf_path",
    "source_path",
]


# ============================================================
# Helpers
# ============================================================

def norm_name(x):
    """
    Normalize only the PDF filename for matching.
    """
    x = str(x).replace("\\", "/").split("/")[-1]
    x = " ".join(x.strip().lower().split())
    return x


def is_year_folder(x):
    return bool(re.fullmatch(r"\d{4}", str(x)))


def extract_mine_id_from_faiss_dir(index_dir):
    """
    faiss_5fa..._index -> 5fa...
    """
    m = re.match(r"faiss_(.*)_index$", index_dir.name)
    if m:
        return m.group(1)
    return None


def get_pdf_name_from_metadata(meta):
    """
    Try several common metadata fields and return the basename.
    """
    for key in PDF_KEYS:
        value = meta.get(key, "")
        if value not in ["", None]:
            return str(value).replace("\\", "/").split("/")[-1]
    return ""


def build_pdf_lookup():
    """
    Build lookup from current file locations:

      (mine_id, normalized_pdf_filename) -> (year, full_pdf_path)

    Only PDFs sitting inside 4-digit year folders are used.
    PDFs still in "other" are ignored.
    """
    temp = {}

    for pdf in DATA_ROOT.glob("*/*/*.pdf"):
        rel = pdf.relative_to(DATA_ROOT)

        if len(rel.parts) < 3:
            continue

        mine_id = rel.parts[0]
        folder = rel.parts[1]

        if not is_year_folder(folder):
            continue

        key = (mine_id, norm_name(pdf.name))
        temp.setdefault(key, []).append((folder, pdf))

    lookup = {}
    ambiguous = {}

    for key, vals in temp.items():
        if len(vals) == 1:
            lookup[key] = vals[0]
        else:
            ambiguous[key] = vals

    return lookup, ambiguous


def load_faiss_docstore(pkl_path):
    """
    Load LangChain FAISS index.pkl.

    Usually index.pkl is:
      (docstore, index_to_docstore_id)

    We edit docstore._dict[doc_id].metadata in place.
    """
    with open(pkl_path, "rb") as f:
        obj = pickle.load(f)

    if isinstance(obj, tuple) and len(obj) >= 1:
        docstore = obj[0]
    else:
        docstore = obj

    docs = getattr(docstore, "_dict", None)

    if docs is None:
        raise ValueError(f"Could not find docstore._dict in {pkl_path}")

    return obj, docs


def patch_one_index(index_dir, lookup, ambiguous, apply=False):
    mine_id = extract_mine_id_from_faiss_dir(index_dir)
    pkl_path = index_dir / "index.pkl"

    if mine_id is None:
        return []

    if not pkl_path.exists():
        return []

    obj, docs = load_faiss_docstore(pkl_path)

    audit_rows = []
    n_changed = 0

    for doc_id, doc in docs.items():
        meta = getattr(doc, "metadata", None)

        if meta is None:
            audit_rows.append({
                "mine_id": mine_id,
                "index_dir": str(index_dir),
                "doc_id": doc_id,
                "pdf_name": "",
                "status": "no_metadata",
                "old_year": "",
                "new_year": "",
                "old_source": "",
                "new_source": "",
            })
            continue

        pdf_name = get_pdf_name_from_metadata(meta)

        if not pdf_name:
            audit_rows.append({
                "mine_id": mine_id,
                "index_dir": str(index_dir),
                "doc_id": doc_id,
                "pdf_name": "",
                "status": "no_pdf_name_in_metadata",
                "old_year": "",
                "new_year": "",
                "old_source": str(meta.get("source", "")),
                "new_source": "",
            })
            continue

        key = (mine_id, norm_name(pdf_name))

        if key in ambiguous:
            audit_rows.append({
                "mine_id": mine_id,
                "index_dir": str(index_dir),
                "doc_id": doc_id,
                "pdf_name": pdf_name,
                "status": "ambiguous_duplicate_pdf_name",
                "old_year": "",
                "new_year": "",
                "old_source": str(meta.get("source", "")),
                "new_source": "",
            })
            continue

        if key not in lookup:
            audit_rows.append({
                "mine_id": mine_id,
                "index_dir": str(index_dir),
                "doc_id": doc_id,
                "pdf_name": pdf_name,
                "status": "no_matching_pdf_in_year_folder",
                "old_year": "",
                "new_year": "",
                "old_source": str(meta.get("source", "")),
                "new_source": "",
            })
            continue

        new_year, new_pdf_path = lookup[key]

        old_year = ""
        for ykey in YEAR_KEYS:
            if ykey in meta and meta.get(ykey, "") not in ["", None]:
                old_year = str(meta.get(ykey))
                break

        old_source = str(meta.get("source", ""))

        changed = False

        # Update all existing year-like keys, and always ensure year_pdf exists.
        keys_to_update = set(k for k in YEAR_KEYS if k in meta)
        keys_to_update.add("year_pdf")

        for ykey in keys_to_update:
            if str(meta.get(ykey, "")) != str(new_year):
                meta[ykey] = str(new_year)
                changed = True

        # Make sure pdf_name is clean.
        if meta.get("pdf_name", "") != new_pdf_path.name:
            meta["pdf_name"] = new_pdf_path.name
            changed = True

        # Update path-like metadata only if the field already looked like a path.
        for pkey in ["source", "file_path", "filepath", "path", "pdf_path", "source_path"]:
            if pkey in meta:
                old_val = str(meta.get(pkey, ""))

                if "/" in old_val or "\\" in old_val:
                    new_val = str(new_pdf_path)

                    if old_val != new_val:
                        meta[pkey] = new_val
                        changed = True

        status = "changed" if changed else "already_correct"

        if changed:
            n_changed += 1

        audit_rows.append({
            "mine_id": mine_id,
            "index_dir": str(index_dir),
            "doc_id": doc_id,
            "pdf_name": pdf_name,
            "status": status,
            "old_year": old_year,
            "new_year": new_year,
            "old_source": old_source,
            "new_source": str(new_pdf_path),
        })

    if apply and n_changed > 0:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = pkl_path.with_suffix(f".pkl.bak_{timestamp}")

        shutil.copy2(pkl_path, backup_path)

        with open(pkl_path, "wb") as f:
            pickle.dump(obj, f)

        print(f"  WROTE:  {pkl_path}")
        print(f"  BACKUP: {backup_path}")

    print(f"{index_dir.name}: changed {n_changed} metadata docs")

    return audit_rows


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually write changes. Without this, only dry-runs.",
    )

    parser.add_argument(
        "--faiss-root",
        default=None,
        help="Optional FAISS root, e.g. faiss_indexes or faiss_indexes_NEW.",
    )

    parser.add_argument(
        "--mine-id",
        default=None,
        help="Optional mine ID to patch only one FAISS index.",
    )

    args = parser.parse_args()

    print("\nBuilding lookup from current PDF folders...")
    lookup, ambiguous = build_pdf_lookup()

    print(f"Unique PDFs in year folders: {len(lookup):,}")
    print(f"Ambiguous duplicate PDF names: {len(ambiguous):,}")

    if ambiguous:
        print("\nFirst ambiguous examples:")
        for i, (key, vals) in enumerate(ambiguous.items()):
            if i >= 10:
                break
            print(" ", key)
            for _, pdf in vals:
                print("    ", pdf)

    if args.faiss_root:
        faiss_roots = [ROOT / args.faiss_root]
    else:
        faiss_roots = [p for p in DEFAULT_FAISS_ROOTS if p.exists()]

    print("\nFAISS roots to check:")
    for p in faiss_roots:
        print(" ", p)

    if args.mine_id:
        print(f"\nOnly checking mine_id: {args.mine_id}")

    print("\nMode:", "APPLY" if args.apply else "DRY RUN")
    print()

    all_audit_rows = []

    for faiss_root in faiss_roots:
        if not faiss_root.exists():
            print(f"Skipping missing FAISS root: {faiss_root}")
            continue

        for index_dir in sorted(faiss_root.glob("faiss_*_index")):
            pkl_path = index_dir / "index.pkl"

            if not pkl_path.exists():
                continue

            mine_id = extract_mine_id_from_faiss_dir(index_dir)

            if args.mine_id is not None and mine_id != args.mine_id:
                continue

            rows = patch_one_index(
                index_dir=index_dir,
                lookup=lookup,
                ambiguous=ambiguous,
                apply=args.apply,
            )

            all_audit_rows.extend(rows)

    OUT_AUDIT.parent.mkdir(parents=True, exist_ok=True)

    audit = pd.DataFrame(all_audit_rows)

    audit.to_csv(
        OUT_AUDIT,
        index=False,
        quoting=csv.QUOTE_ALL,
        escapechar="\\",
    )

    print("\nAudit saved to:")
    print(OUT_AUDIT)

    if len(audit) > 0:
        print("\nStatus summary:")
        print(audit["status"].value_counts().to_string())

        print("\nExamples of changed/already-correct rows:")
        show = audit[
            audit["status"].isin(["changed", "already_correct"])
        ][
            ["mine_id", "pdf_name", "status", "old_year", "new_year", "old_source", "new_source"]
        ].head(20)

        if len(show) > 0:
            print(show.to_string(index=False))
        else:
            print("None")

    else:
        print("\nNo audit rows produced. Check --mine-id and --faiss-root.")

    if not args.apply:
        print("\nThis was a dry run. To apply changes, add --apply.")


if __name__ == "__main__":
    main()