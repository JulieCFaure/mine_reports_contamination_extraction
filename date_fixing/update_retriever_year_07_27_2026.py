import os
import re
import shutil
from collections import defaultdict
from pathlib import Path

import pandas as pd

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceBgeEmbeddings


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

FAISS_ROOT = Path(
    "/home/EAWAG/faurejul/GWF_NLP_Code/faiss_indexes_NEW"
)

# CHANGE THIS LINE:
# Folder containing: mine folder / year folder / PDF
PDF_ROOT = Path(
    "/home/EAWAG/faurejul/GWF_NLP_Code/Data/BC_Mines"
)


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def normalize_name(value):
    return str(value).strip().lower()


def get_mine_name_from_index(index_dir):
    """
    Convert:
    faiss_5fa1e3ec4635c865df00c420_index
    to:
    5fa1e3ec4635c865df00c420
    """

    name = index_dir.name
    name = name.removeprefix("faiss_")
    name = name.removesuffix("_all_index")
    name = name.removesuffix("_index")

    return normalize_name(name)


def is_year_folder(folder_name):
    return bool(
        re.fullmatch(
            r"(19|20)\d{2}",
            str(folder_name).strip(),
        )
    )


# ---------------------------------------------------------
# Find PDFs using:
# mine folder + PDF filename
# ---------------------------------------------------------

reports_by_key = defaultdict(list)


for mine_folder in sorted(PDF_ROOT.iterdir()):

    if not mine_folder.is_dir():
        continue

    mine_name = normalize_name(mine_folder.name)

    for year_folder in sorted(mine_folder.iterdir()):

        if not year_folder.is_dir():
            continue

        if not is_year_folder(year_folder.name):
            continue

        year = int(year_folder.name)

        for pdf_path in year_folder.rglob("*.pdf"):

            pdf_name = normalize_name(pdf_path.name)

            key = (
                mine_name,
                pdf_name,
            )

            reports_by_key[key].append({
                "year": year,
                "path": str(pdf_path),
            })


print("Mine/PDF combinations found:", len(reports_by_key))


# ---------------------------------------------------------
# Resolve duplicate PDF names
# ---------------------------------------------------------

year_map = {}
skipped = []


for key, reports in sorted(reports_by_key.items()):

    mine_name, pdf_name = key

    # One report with this name in this mine
    if len(reports) == 1:
        year_map[key] = reports[0]["year"]
        continue

    # More than one report with the same filename in the mine
    print("\n" + "=" * 70)
    print("Duplicate PDF name found")
    print("Mine:", mine_name)
    print("PDF:", pdf_name)

    for report in reports:
        print(
            f"  Folder year {report['year']}: "
            f"{report['path']}"
        )

    while True:

        answer = input(
            "Enter the correct four-digit report year, "
            "or press Enter to skip: "
        ).strip()

        if answer == "":
            skipped.append({
                "mine_name": mine_name,
                "pdf_name": pdf_name,
                "reason": "duplicate skipped by user",
            })

            print("Skipped.")
            break

        if is_year_folder(answer):
            year_map[key] = int(answer)
            print("Selected year:", answer)
            break

        print("Please enter a four-digit year, such as 2022.")


print("\nResolved mine/PDF combinations:", len(year_map))
print("Skipped duplicate combinations:", len(skipped))


# ---------------------------------------------------------
# Load embedding configuration
#
# This is needed to load FAISS.
# The PDFs are not re-embedded.
# ---------------------------------------------------------

embeddings = HuggingFaceBgeEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)


# ---------------------------------------------------------
# Update saved FAISS metadata
# ---------------------------------------------------------

summary = []


for index_dir in sorted(FAISS_ROOT.iterdir()):

    if not index_dir.is_dir():
        continue

    index_faiss = index_dir / "index.faiss"
    index_pickle = index_dir / "index.pkl"

    if not index_faiss.exists() or not index_pickle.exists():
        continue

    mine_name = get_mine_name_from_index(index_dir)

    print("\n" + "=" * 70)
    print("Updating retriever:", index_dir.name)
    print("Mine:", mine_name)

    vectorstore = FAISS.load_local(
        str(index_dir),
        embeddings,
        allow_dangerous_deserialization=True,
    )

    total_chunks = 0
    matched_chunks = 0
    changed_chunks = 0
    unmatched_chunks = 0

    for doc in vectorstore.docstore._dict.values():

        total_chunks += 1

        metadata = doc.metadata or {}

        source = metadata.get("source", "")
        pdf_name = normalize_name(
            os.path.basename(str(source))
        )

        key = (
            mine_name,
            pdf_name,
        )

        if key not in year_map:
            unmatched_chunks += 1
            continue

        matched_chunks += 1

        corrected_year = year_map[key]
        old_year = metadata.get("year")

        if str(old_year) == str(corrected_year):
            continue

        # Preserve the original value the first time it is changed
        if "year_original" not in metadata:
            metadata["year_original"] = old_year

        metadata["year"] = corrected_year
        metadata["year_source"] = "current mine/year folder"

        doc.metadata = metadata

        changed_chunks += 1

    # Only overwrite the saved retriever when something changed
    if changed_chunks > 0:

        backup_faiss = (
            index_dir / "index_before_year_fix.faiss"
        )

        backup_pickle = (
            index_dir / "index_before_year_fix.pkl"
        )

        # Create backups only once
        if not backup_faiss.exists():
            shutil.copy2(
                index_faiss,
                backup_faiss,
            )

        if not backup_pickle.exists():
            shutil.copy2(
                index_pickle,
                backup_pickle,
            )

        vectorstore.save_local(
            str(index_dir)
        )

    summary.append({
        "mine_name": mine_name,
        "index": index_dir.name,
        "total_chunks": total_chunks,
        "matched_chunks": matched_chunks,
        "changed_chunks": changed_chunks,
        "unmatched_chunks": unmatched_chunks,
    })

    print("Total chunks:", total_chunks)
    print("Matched chunks:", matched_chunks)
    print("Changed chunks:", changed_chunks)
    print("Unmatched chunks:", unmatched_chunks)


# ---------------------------------------------------------
# Save summary
# ---------------------------------------------------------

summary_df = pd.DataFrame(summary)

summary_path = (
    FAISS_ROOT
    / "year_metadata_update_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False,
)


if skipped:

    skipped_df = pd.DataFrame(skipped)

    skipped_path = (
        FAISS_ROOT
        / "year_metadata_update_skipped.csv"
    )

    skipped_df.to_csv(
        skipped_path,
        index=False,
    )

    print("Skipped matches saved:", skipped_path)


print("\nUpdate complete.")
print("Summary saved:", summary_path)

if not summary_df.empty:
    print(
        "Total chunks changed:",
        summary_df["changed_chunks"].sum(),
    )