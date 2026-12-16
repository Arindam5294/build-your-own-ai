# Browser agent using Playwright. Picks actions by simple rule-based planning.
from playwright.sync_api import sync_playwright

class BrowserAgent:
    def __init__(self, headless=True):
        self.headless = headless
    def run(self, url, actions):
        with sync_playwright() as p:
            b = p.chromium.launch(headless=self.headless)
            page = b.new_page()
            page.goto(url)
            for action in actions:
                kind = action.get("type"); sel = action.get("selector"); text = action.get("text")
                if kind == "click":
                    page.click(sel)
                elif kind == "fill":
                    page.fill(sel, text)
                elif kind == "press":
                    page.keyboard.press(text)
                elif kind == "goto":
                    page.goto(text)
            b.close()
            return f"ran {len(actions)} actions"

if __name__ == "__main__":
    agent = BrowserAgent()
    try:
        print(agent.run("about:blank", []))
    except Exception as e:
        print(f"browser unavailable (headless CI): {type(e).__name__}: {e}")
