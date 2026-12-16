# 29 KV cache
A real KV-cache implementation for a transformer decoder: keys/values computed once
per decoding step and reused, and we **verify cached incremental decoding produces
outputs identical to full (non-cached) recomputation**.
Run: `python 29-kv-cache/main.py`
