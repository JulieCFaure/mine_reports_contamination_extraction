from pathlib import Path
import pandas as pd

from Helper_functions.download_data_functions import download_pdfs_from_page


csv_path = "Data/BC_Mines/bc_mine_lookup.csv"  # change to your actual CSV path
data_root = Path("Data/BC_Mines")

df = pd.read_csv(csv_path)

for _, row in df.iterrows():
    mine_id = str(row["ID"]).strip()
    mine_name = str(row["JF_Name"]).strip()

    # skip missing IDs
    if mine_id == "" or mine_id.lower() == "nan":
        print(f"No ID, skipping: {mine_name}")
        continue

    data_dir = data_root / mine_id
    docs_url = f"https://mines.nrs.gov.bc.ca/mine/{mine_id}/docs"

    # skip if already downloaded
    if data_dir.exists() and len(list(data_dir.rglob("*.pdf"))) > 0:
        print(f"Already downloaded, skipping: {mine_name} / {mine_id}")
        continue

    print("\n==============================")
    print(f"Downloading: {mine_name}")
    print(mine_id)
    print(docs_url)

    try:
        download_pdfs_from_page(
            docs_url,
            output_dir=data_dir,
            headless=True
        )

    except Exception as e:
        print(f"FAILED: {mine_name} / {mine_id}")
        print(e)
        continue