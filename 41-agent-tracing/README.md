# 41 Agent tracing
Real distributed tracing: spans record start/end/duration and parent-child links; a
tree validator confirms there is exactly one root and every child references an
existing parent. Structure is exported as JSON.
Run: `python 41-agent-tracing/main.py`
