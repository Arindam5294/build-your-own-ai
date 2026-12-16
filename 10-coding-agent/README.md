# 10 Coding agent
A real coding agent loop: it **generates code** from a prompt, writes it to a
module, **runs a test script** in a subprocess, inspects stdout/stderr, and
**patches & retries** until the tests pass (max 3 rounds).
Run: `python 10-coding-agent/main.py`
