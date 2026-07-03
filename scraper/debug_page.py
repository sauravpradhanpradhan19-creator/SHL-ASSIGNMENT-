"""
debug_page.py
=============
One-off diagnostic script. Run this FIRST if scrape_catalog.py times out
waiting for the table. It loads the catalog page with a real (non-headless
by default) browser, waits, and saves a screenshot + the full rendered HTML
so we can see exactly what's blocking scraping (cookie banner? bot-check
interstitial? different markup entirely?).

Usage:
    python debug_page.py
Then look at debug_screenshot.png and debug_page.html in this folder.
"""
from playwright.sync_api import sync_playwright

URL = "https://www.shl.com/products/product-catalog/?start=0&type=1&type=1"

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
    # Reduce the most common headless-detection fingerprint.
    context.add_init_script(
        "Object.defineProperty(navigator, 'webdriver', {get: () => undefined})"
    )
    page = context.new_page()
    print("Navigating...")
    page.goto(URL, timeout=30000, wait_until="networkidle")
    print("Waiting a bit for any client-side rendering / consent banners...")
    page.wait_for_timeout(3000)

    # Try to dismiss a cookie-consent banner if one exists (common blockers).
    for label in ["Accept", "Accept All", "I Accept", "Allow all", "Agree"]:
        try:
            btn = page.get_by_text(label, exact=False).first
            if btn.is_visible(timeout=1000):
                btn.click(timeout=1000)
                print(f"Clicked a consent button matching '{label}'")
                page.wait_for_timeout(2000)
                break
        except Exception:
            pass

    page.screenshot(path="debug_screenshot.png", full_page=True)
    html = page.content()
    with open("debug_page.html", "w", encoding="utf-8") as f:
        f.write(html)

    print("Saved debug_screenshot.png and debug_page.html")
    print("Page title:", page.title())
    print("Contains 'Individual Test Solutions':", "Individual Test Solutions" in html)
    print("Contains '<table':", "<table" in html.lower())
    print("Contains 'cloudflare' or 'captcha' or 'are you human':",
          any(w in html.lower() for w in ["cloudflare", "captcha", "are you human", "verify you are"]))

    browser.close()
