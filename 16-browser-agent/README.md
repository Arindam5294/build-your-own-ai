# 16 Browser agent
A browser agent that drives a **real Chrome browser via Playwright**: it loads a
page, reads an element, clicks a button and verifies the DOM changed. If the
browser is unavailable in the sandbox it transparently falls back to an HTTP+bs4
parse/simulate path.
Run: `python 16-browser-agent/main.py`
