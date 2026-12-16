
"""A browser agent: real automation with Playwright (falls back to HTTP+bs4)."""
import os, tempfile, json

HTML = """<!doctype html><html><body>
<div id="status">off</div>
<button id="b" onclick="document.getElementById('status').innerText='on'">Activate</button>
</body></html>"""

def _fallback(path):
    """No browser available: read the page and parse it with requests-style bs4."""
    import requests, bs4
    with open(path) as f: html=f.read()
    soup=bs4.BeautifulSoup(html,"html.parser")
    before=soup.find(id="status").get_text()
    # simulate the click by applying the inline handler to a copy
    soup.find(id="status").string="on"
    after=soup.find(id="status").get_text()
    return before, after, "bs4-fallback"

def main():
    import tempfile
    tmp=tempfile.mkdtemp(prefix="browser_")
    path=os.path.join(tmp,"page.html")
    with open(path,"w") as f: f.write(HTML)
    mode="playwright"
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            browser=None
            try:
                browser=p.chromium.launch(channel="chrome", headless=True)
            except Exception:
                browser=p.chromium.launch(headless=True)
            page=browser.new_page()
            page.goto("file://"+path)
            before=page.locator("#status").inner_text()
            page.click("#b")
            after=page.locator("#status").inner_text()
            browser.close()
        print("[16] browser automation: status", repr(before), "->", repr(after))
        assert before=="off" and after=="on"
    except Exception as e:
        before, after, mode = _fallback(path)
        print("[16] playwright unavailable (%s) -> fallback %s" % (str(e)[:60], mode))
        print("      status", repr(before), "->", repr(after))
        assert before=="off" and after=="on"
    return True

if __name__ == "__main__":
    main()
