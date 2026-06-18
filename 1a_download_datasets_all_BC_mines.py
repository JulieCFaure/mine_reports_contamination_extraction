from pathlib import Path
import re
import time
from playwright.sync_api import sync_playwright

from Helper_functions.download_data_functions import download_pdfs_from_page


def safe_name(x):
    x = re.sub(r'[<>:"/\\|?*]+', "_", x)
    x = re.sub(r"\s+", " ", x).strip()
    return x[:100]


def get_bc_mines():
    url = "https://mines.nrs.gov.bc.ca/mines"

    mines = {}

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        page.goto(url, wait_until="domcontentloaded", timeout=120000)
        page.wait_for_load_state("networkidle")
        time.sleep(3)

        # scroll to load all mines
        for _ in range(20):
            page.mouse.wheel(0, 3000)
            time.sleep(0.5)

        links = page.eval_on_selector_all(
            "a[href]",
            "els => els.map(a => ({href: a.href, text: a.innerText}))"
        )

        browser.close()

    for link in links:
        href = link["href"]
        name = link["text"].strip()

        match = re.search(r"/mine/([^/?#]+)", href)

        if match:
            mine_id = match.group(1)
            docs_url = f"https://mines.nrs.gov.bc.ca/mine/{mine_id}/docs"

            if name:
                mines[mine_id] = {
                    "mine_id": mine_id,
                    "name": name,
                    "docs_url": docs_url
                }

    return list(mines.values())


mines = get_bc_mines()

print(f"Found {len(mines)} mines")

for mine in mines:
    mine_id = mine["mine_id"]
    docs_url = mine["docs_url"]

    print("\n==============================")
    print(mine_id)
    print(docs_url)

    download_pdfs_from_page(
        docs_url,
        output_dir=Path("Data/BC_Mines") / mine_id
    )