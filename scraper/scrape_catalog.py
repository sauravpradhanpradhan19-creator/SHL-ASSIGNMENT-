"""
scrape_catalog.py
==================
Scrapes the SHL Product Catalog (https://www.shl.com/products/product-catalog/),
restricted to "Individual Test Solutions" (type=1), and writes a structured
JSON file that the recommender agent consumes.

IMPORTANT -- why this uses Playwright, not plain requests+BeautifulSoup:
The catalog table on shl.com is populated client-side by JavaScript after
page load (confirmed by comparing a raw `requests.get()` response, which
returns an empty/unrendered shell, against a browser-rendered fetch, which
shows the fully populated table). A plain HTTP client will never see the
rows. Playwright drives a real headless Chromium browser, waits for the
table to render, then reads the resulting DOM -- this is the correct tool
for this specific site, not a workaround.

WHY THIS EXISTS AS A SEPARATE SCRIPT (see approach doc for full discussion):
The catalog has ~380 Individual Test Solutions spread across 32 listing
pages (12 items/page), each with its own detail page holding the
description, job levels, and languages. This is a one-time offline scrape,
run with normal internet access (your laptop, CI, or a pre-deploy step) to
produce/refresh data/catalog.json. The live service only ever reads that
JSON file at request time -- it never scrapes SHL on the fly.

Usage:
    pip install playwright beautifulsoup4
    playwright install chromium
    python scrape_catalog.py --out ../data/catalog.json

Re-run periodically (e.g. monthly via cron/CI) to keep the catalog fresh.
"""
import argparse
import json
import re
import time

from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright

BASE = "https://www.shl.com"
LIST_URL = BASE + "/products/product-catalog/"

TEST_TYPE_MAP = {
    "A": "Ability & Aptitude",
    "B": "Biodata & Situational Judgement",
    "C": "Competencies",
    "D": "Development & 360",
    "E": "Assessment Exercises",
    "K": "Knowledge & Skills",
    "P": "Personality & Behavior",
    "S": "Simulations",
}


def get_rendered_html(page, url, wait_selector="table", timeout=20000, retries=3):
    last_err = None
    for attempt in range(retries):
        try:
            page.goto(url, timeout=timeout, wait_until="networkidle")
            page.wait_for_timeout(1500)
            _dismiss_cookie_banner(page)
            page.wait_for_selector(wait_selector, timeout=timeout)
            page.wait_for_timeout(500)
            return page.content()
        except Exception as e:
            last_err = e
            time.sleep(1.5 ** attempt)
    raise last_err


def _dismiss_cookie_banner(page):
    for label in ["Accept", "Accept All", "I Accept", "Allow all", "Agree"]:
        try:
            btn = page.get_by_text(label, exact=False).first
            if btn.is_visible(timeout=800):
                btn.click(timeout=800)
                page.wait_for_timeout(1000)
                return
        except Exception:
            pass


def parse_listing_html(html):
    soup = BeautifulSoup(html, "html.parser")
    items = []
    for table in soup.find_all("table"):
        header_row = table.find("tr")
        header_text = header_row.get_text(" ", strip=True) if header_row else ""
        if "Individual Test Solutions" not in header_text:
            continue
        for row in table.find_all("tr")[1:]:
            cols = row.find_all("td")
            if not cols:
                continue
            link = cols[0].find("a")
            if not link:
                continue
            name = link.get_text(strip=True)
            url = link.get("href", "")
            if url and not url.startswith("http"):
                url = BASE + url
            type_text = cols[-1].get_text(" ", strip=True)
            type_codes = [c for c in type_text.split() if c in TEST_TYPE_MAP]
            if name and url:
                items.append({"name": name, "url": url, "test_type": type_codes})
    return items


def discover_total_pages(page):
    html = get_rendered_html(page, LIST_URL + "?type=1")
    soup = BeautifulSoup(html, "html.parser")
    starts = [0]
    for a in soup.find_all("a", href=True):
        m = re.search(r"[?&]start=(\d+)", a["href"])
        if m:
            starts.append(int(m.group(1)))
    return max(starts) // 12 + 1


def scrape_detail_page(page, item):
    try:
        html = get_rendered_html(page, item["url"], wait_selector="body", timeout=15000)
    except Exception as e:
        item.update(description="", job_levels=[], languages=[], scrape_error=str(e))
        return item

    soup = BeautifulSoup(html, "html.parser")

    def section_text(keyword):
        heading = soup.find(lambda t: t.name in ("h2", "h3", "h4")
                             and keyword in t.get_text(strip=True).lower())
        if not heading:
            return None
        nxt = heading.find_next(["p", "ul"])
        return nxt.get_text(", ", strip=True) if nxt else None

    description = section_text("description")
    if not description:
        p = soup.find("p")
        description = p.get_text(" ", strip=True) if p else ""

    job_levels_raw = section_text("job level") or ""
    languages_raw = section_text("language") or ""

    item["description"] = description
    item["job_levels"] = [s.strip() for s in job_levels_raw.split(",") if s.strip()]
    item["languages"] = [s.strip() for s in languages_raw.split(",") if s.strip()]
    return item


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../data/catalog.json")
    ap.add_argument("--skip-details", action="store_true",
                     help="Only scrape listing pages (name/url/test_type), skip per-item descriptions")
    args = ap.parse_args()

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            args=["--disable-blink-features=AutomationControlled"],
        )
        context = browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            ),
            viewport={"width": 1366, "height": 900},
        )
        context.add_init_script(
            "Object.defineProperty(navigator, 'webdriver', {get: () => undefined})"
        )
        page = context.new_page()

        total_pages = discover_total_pages(page)
        print(f"Discovered {total_pages} listing pages")

        all_items = []
        for p_idx in range(total_pages):
            start = p_idx * 12
            url = f"{LIST_URL}?start={start}&type=1&type=1"
            html = get_rendered_html(page, url)
            page_items = parse_listing_html(html)
            all_items.extend(page_items)
            print(f"  page {p_idx+1}/{total_pages}: +{len(page_items)} items (total {len(all_items)})")

        seen = set()
        deduped = []
        for it in all_items:
            if it["url"] not in seen:
                seen.add(it["url"])
                deduped.append(it)
        all_items = deduped
        print(f"Total unique Individual Test Solutions: {len(all_items)}")

        if not args.skip_details:
            print("Fetching detail pages (description / job levels / languages)...")
            for i, item in enumerate(all_items):
                scrape_detail_page(page, item)
                if (i + 1) % 25 == 0:
                    print(f"  {i+1}/{len(all_items)} detail pages done")

        browser.close()

    for idx, it in enumerate(all_items):
        it["id"] = f"shl-{idx:04d}"

    with open(args.out, "w") as f:
        json.dump(all_items, f, indent=2)
    print(f"Wrote {len(all_items)} items to {args.out}")


if __name__ == "__main__":
    main()
