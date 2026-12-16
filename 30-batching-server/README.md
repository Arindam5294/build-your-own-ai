# 30 Batching server
A dynamic-batching inference server: requests queue up and are processed in batches
when the batch fills or a flush timer expires. Measures average latency and batch
count (batching collapses many requests into few GPU-friendly batches).
Run: `python 30-batching-server/main.py`
