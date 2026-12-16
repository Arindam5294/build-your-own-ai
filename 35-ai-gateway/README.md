# 35 AI gateway
A real AI gateway placed in front of a model backend: a **sliding-window rate
limiter** returns HTTP 429 once a key exceeds its allowance, and per-request
**token/cost accounting** is tracked.
Run: `python 35-ai-gateway/main.py`
