# 36 Prompt caching
Real prompt/prefix caching: identical request prefixes are hashed and their prefill
result reused, so repeat prefixes hit the cache and save token recomputation.
Run: `python 36-prompt-caching/main.py`
