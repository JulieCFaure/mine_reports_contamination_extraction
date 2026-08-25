from pathlib import Path
import pandas as pd
import traceback

from Helper_functions.build_and_save_retriever import build_and_save_retriever


search_kwargs = 3500

data_root = Path("./Data/Australia_Mines")
index_root = Path("./faiss_indexes")
index_root.mkdir(parents=True, exist_ok=True)

summary_path = index_root / "australia_faiss_build_summary.csv"

summary = []

mine_dirs = [p for p in data_root.iterdir() if p.is_dir()]

print(f"Found {len(mine_dirs)} mine folders")

# test first if needed
# mine_dirs = mine_dirs[:2]

for mine_dir in mine_dirs:
    mine_id = mine_dir.name
    index_dir = index_root / f"faiss_{mine_id}_index"

    print("\n" + "=" * 80)
    print(f"Building retriever for: {mine_id}")
    print(f"Data:  {mine_dir}")
    print(f"Index: {index_dir}")
    print("=" * 80)

    pdfs = list(mine_dir.rglob("*.pdf"))

    row = {
        "mine_id": mine_id,
        "data_dir": str(mine_dir),
        "index_dir": str(index_dir),
        "n_pdfs": len(pdfs),
        "n_chunks": None,
        "n_failed_pdfs": None,
        "status": None,
        "error": None,
    }

    try:
        if len(pdfs) == 0:
            print("No PDFs found, skipping.")
            row["status"] = "no_pdfs"

        elif (index_dir / "index.faiss").exists():
            print("Index already exists, skipping.")
            row["status"] = "already_exists"

        else:
            retriever, failed_pdfs = build_and_save_retriever(
                data_dir=str(mine_dir),
                index_dir=str(index_dir),
                search_kwargs=search_kwargs,
                chunk_size=1000,
                chunk_overlap=200,
                skip_first_pages=1,
                top_frac=0.1,
                bottom_frac=0.1,
            )

            row["n_chunks"] = retriever.vectorstore.index.ntotal
            row["n_failed_pdfs"] = len(failed_pdfs)
            row["status"] = "success"

    except Exception as e:
        print(f"FAILED for {mine_id}")
        print(e)

        row["status"] = "failed"
        row["error"] = traceback.format_exc()

        # important: this makes it continue to the next mine
        pass

    summary.append(row)

    # save after every mine, so progress is not lost
    pd.DataFrame(summary).to_csv(summary_path, index=False)

print("\nDone.")
print(f"Summary saved to: {summary_path}")