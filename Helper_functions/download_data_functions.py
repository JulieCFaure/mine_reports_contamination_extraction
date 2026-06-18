from pathlib import Path
from urllib.parse import urlparse, unquote
import re
import time
import requests

from playwright.sync_api import sync_playwright


def download_pdfs_from_page(
    page_url,
    output_dir="downloaded_pdfs",
    headless=True,
    scroll_rounds=8,
    scroll_pause=1.0,
    extra_wait=2.0,
    pdf_patterns=None,
    timeout=300,
):
    """
    Download PDF documents linked from a JS-rendered page.

    If filename starts with a 4-digit year, save to:
        output_dir/<year>/
    otherwise save to:
        output_dir/other/

    Returns
    -------
    list[Path]
        Downloaded file paths.
    """

    if pdf_patterns is None:
        pdf_patterns = [".pdf", "/download"]

    def sanitize_filename(name):
        name = unquote(name)
        name = re.sub(r'[<>:"/\\|?*]+', "_", name)
        name = re.sub(r"\s+", " ", name).strip()
        return name[:200] if name else "file.pdf"

    def filename_from_url(url, fallback_index):
        path_name = Path(urlparse(url).path).name
        if path_name.lower().endswith(".pdf"):
            return sanitize_filename(path_name)
        return f"document_{fallback_index:03d}.pdf"

    def get_year_folder(filename):
        match = re.match(r"^(\d{4})\b", filename)
        if match:
            return match.group(1)
        return "other"

    def collect_candidate_links(page):
        page.wait_for_load_state("networkidle")
        time.sleep(extra_wait)

        for _ in range(scroll_rounds):
            page.mouse.wheel(0, 3000)
            time.sleep(scroll_pause)

        hrefs = page.eval_on_selector_all(
            "a[href]",
            "els => els.map(a => a.href).filter(Boolean)"
        )

        urls = set()
        for href in hrefs:
            href_l = href.lower()
            if any(pat in href_l for pat in pdf_patterns):
                urls.add(href)

        return sorted(urls)

    def download_file(url, output_path):
        with requests.get(url, stream=True, timeout=timeout) as r:
            r.raise_for_status()

            content_type = r.headers.get("content-type", "").lower()
            if "pdf" not in content_type and not url.lower().endswith(".pdf"):
                print(f"Warning: {url} may not be a PDF (content-type={content_type})")

            with open(output_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)

    root_outdir = Path(output_dir)
    root_outdir.mkdir(parents=True, exist_ok=True)
    downloaded_files = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        page = browser.new_page()

        print(f"Opening: {page_url}")
        page.goto(page_url, wait_until="domcontentloaded", timeout=120000)

        file_urls = collect_candidate_links(page)
        browser.close()

    if not file_urls:
        print("No matching links found.")
        return downloaded_files

    print(f"Found {len(file_urls)} candidate document links.")

    for i, file_url in enumerate(file_urls, start=1):
        try:
            filename = filename_from_url(file_url, i)

            year_folder = get_year_folder(filename)
            outdir = root_outdir / year_folder
            outdir.mkdir(parents=True, exist_ok=True)

            output_path = outdir / filename

            if output_path.exists():
                stem = output_path.stem
                suffix = output_path.suffix or ".pdf"
                counter = 2
                while (outdir / f"{stem}_{counter}{suffix}").exists():
                    counter += 1
                output_path = outdir / f"{stem}_{counter}{suffix}"

            print(f"[{i}/{len(file_urls)}] Downloading {file_url}")
            download_file(file_url, output_path)
            downloaded_files.append(output_path)
            print(f"    saved -> {output_path}")

        except Exception as e:
            print(f"    failed: {file_url}")
            print(f"    reason: {e}")

    return downloaded_files