from pathlib import Path
import re
import time
from urllib.parse import urljoin, urlparse, unquote

import requests
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright


OUTPUT_ROOT = Path("Data/Yukon_Mines")


MINE_PAGES = [
    {
        "name": "Brewery Creek",
        "url": "https://yukon.ca/en/science-and-natural-resources/mining/brewery-creek-mine-licensing-documents",
    },
    {
        "name": "Carmacks Copper",
        "url": "https://yukon.ca/en/science-and-natural-resources/mining/carmacks-copper-mine-licensing-documents",
    },
    {
        "name": "Coffee Gold",
        "url": "https://yukon.ca/en/science-and-natural-resources/mining/view-licensing-documents-major-mines/coffee-gold-project",
    },
    {
        "name": "Eagle Gold",
        "url": "https://yukon.ca/en/science-and-natural-resources/mining/eagle-gold-project-licensing-documents",
    },
    {
        "name": "Keno Hill silver district mining operations",
        "url": "https://yukon.ca/en/science-and-natural-resources/mining/keno-hill-silver-district-mining-licensing-documents",
    },
    {
        "name": "Kudz Ze Kayah",
        "url": "https://yukon.ca/en/science-and-natural-resources/mining/view-licensing-documents-major-mines/kudz-ze-kayah-project",
    },
    {
        "name": "Minto",
        "url": "https://yukon.ca/en/science-and-natural-resources/mining/view-licensing-documents-major-mines/minto-mine-licensing",
    },
    {
        "name": "Sä Dena Hes",
        "url": "https://yukon.ca/en/science-and-natural-resources/mining/sa-dena-hes-mine-licensing-documents",
    },
    {
        "name": "Wolverine",
        "url": "https://yukon.ca/en/science-and-natural-resources/mining/wolverine-mine-licensing-documents",
    },
]


TARGET_SECTIONS = {
    "annual reporting": "annual_reporting",
    "physical reporting": "physical_reporting",
    "physical inspections": "physical_reporting",
    "environmental reporting": "environmental_reporting",
}


def safe_name(x):
    x = str(x).replace("\xa0", " ")
    x = re.sub(r'[<>:"/\\|?*]+', "_", x)
    x = re.sub(r"\s+", " ", x).strip(" .")
    return x[:120]


def infer_year(text):
    text = str(text).replace("\xa0", " ")

    # Prefer a year at the beginning, e.g. "2015 annual report"
    m = re.search(r"^\s*((19|20)\d{2})\b", text)
    if m:
        return m.group(1)

    # Otherwise take any year from the surrounding line
    m = re.search(r"\b(19|20)\d{2}\b", text)
    if m:
        return m.group(0)

    return "unknown_year"


def get_extension(url):
    path = unquote(urlparse(url).path)
    ext = Path(path).suffix.lower()
    return ext if ext else ".pdf"


def download_file(url, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists() and output_path.stat().st_size > 0:
        print(f"  SKIP exists: {output_path}")
        return

    tmp_path = output_path.with_suffix(output_path.suffix + ".part")

    headers = {
        "User-Agent": "Mozilla/5.0"
    }

    with requests.get(url, stream=True, timeout=300, headers=headers) as r:
        r.raise_for_status()

        with open(tmp_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

    tmp_path.rename(output_path)
    print(f"  DOWNLOADED: {output_path}")


def get_page_html_with_playwright(url):
    """
    Yukon.ca may return 403 with plain requests.
    Playwright loads the page like a browser.
    """
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        page.goto(url, wait_until="domcontentloaded", timeout=120000)
        page.wait_for_load_state("networkidle")
        time.sleep(2)

        html = page.content()
        browser.close()

    return html


def get_target_documents(mine_url):
    """
    Finds document links under:
    - Annual reporting
    - Physical reporting / Physical inspections
    - Environmental reporting
    """
    html = get_page_html_with_playwright(mine_url)

    soup = BeautifulSoup(html, "html.parser")
    main = soup.find("main") or soup

    docs = []
    current_section = None

    # Walk through headings and links in page order
    for el in main.find_all(["h2", "h3", "h4", "a"]):

        if el.name in ["h2", "h3", "h4"]:
            heading = el.get_text(" ", strip=True).lower()
            heading = re.sub(r"\s+", " ", heading)

            if heading in TARGET_SECTIONS:
                current_section = heading
            else:
                current_section = None

            continue

        if el.name == "a" and current_section in TARGET_SECTIONS:
            title = el.get_text(" ", strip=True)
            title = re.sub(r"\s+", " ", title.replace("\xa0", " ")).strip()

            href = el.get("href")
            if not href or href.startswith("#") or href.startswith("mailto:"):
                continue

            url = urljoin(mine_url, href)

            # Keep likely document links only
            if not (
                ".pdf" in url.lower()
                or "emr-ftp.gov.yk.ca" in url.lower()
                or "gov.yk.ca" in url.lower()
            ):
                continue

            parent = el.find_parent(["li", "p", "div", "td", "tr"])
            context = parent.get_text(" ", strip=True) if parent else title
            context = re.sub(r"\s+", " ", context.replace("\xa0", " ")).strip()

            year = infer_year(context)
            report_type = TARGET_SECTIONS[current_section]

            docs.append({
                "title": title,
                "context": context,
                "year": year,
                "report_type": report_type,
                "url": url,
            })

    # Deduplicate by URL
    seen = set()
    unique_docs = []

    for doc in docs:
        if doc["url"] not in seen:
            unique_docs.append(doc)
            seen.add(doc["url"])

    return unique_docs


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    for mine in MINE_PAGES:
        mine_name = safe_name(mine["name"])
        mine_url = mine["url"]

        print("\n==============================")
        print(mine_name)
        print(mine_url)

        try:
            docs = get_target_documents(mine_url)
        except Exception as e:
            print(f"ERROR reading mine page: {mine_url}")
            print(e)
            continue

        print(f"Found {len(docs)} target documents")

        for doc in docs:
            year = safe_name(doc["year"])
            report_type = safe_name(doc["report_type"])
            title = safe_name(doc["title"])
            ext = get_extension(doc["url"])

            filename = f"{year} - {title}{ext}"
            output_path = OUTPUT_ROOT / mine_name / year / report_type / filename

            try:
                download_file(doc["url"], output_path)
                time.sleep(0.5)
            except Exception as e:
                print(f"  ERROR downloading: {doc['url']}")
                print(f"  {e}")


if __name__ == "__main__":
    main()