# 13 Tool-calling layer
A structured tool-calling layer: it maps a natural-language instruction to an
intent, **validates arguments against a JSON schema** and executes the tool.
Invalid calls are rejected with clear validation errors.
Run: `python 13-tool-calling-layer/main.py`
