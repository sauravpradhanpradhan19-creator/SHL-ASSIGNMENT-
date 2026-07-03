"""
debug_page2.py
==============
Second-round diagnostic: prints every table's header row text and searches
the rendered page for filter/tab controls, so we can see the REAL page
structure instead of guessing. Run this after debug_page.py has already
saved debug_page.html (this script re-reads that file, no new network
calls needed).

Usage:
    python debug_page2.py
"""
from bs4 import BeautifulSoup

with open("debug_page.html", encoding="utf-8") as f:
    html = f.read()

soup = BeautifulSoup(html, "html.parser")

tables = soup.find_all("table")
print(f"Found {len(tables)} <table> elements on the page.\n")

for i, table in enumerate(tables):
    header_row = table.find("tr")
    header_text = header_row.get_text(" | ", strip=True) if header_row else "(no header row)"
    n_rows = len(table.find_all("tr"))
    print(f"--- Table {i} ({n_rows} rows) ---")
    print("Header:", header_text[:300])
    # print first data row too, if any
    rows = table.find_all("tr")
    if len(rows) > 1:
        print("First data row:", rows[1].get_text(" | ", strip=True)[:300])
    print()

# Look for anything that looks like a type/category filter control
print("=== Elements mentioning 'Individual' or 'Job Solutions' or 'Test Type' ===")
for tag in soup.find_all(string=lambda s: s and ("Individual" in s or "Job Solutions" in s or "Test Type" in s)):
    parent = tag.parent
    print(f"[{parent.name}] {tag.strip()[:150]}")

print("\n=== Checkbox/filter-like inputs ===")
for inp in soup.find_all(["input", "button"]):
    label = inp.get("aria-label") or inp.get_text(strip=True) or inp.get("value") or ""
    if label:
        print(f"[{inp.name}] {label[:100]} | attrs: type={inp.get('type')}, name={inp.get('name')}")
