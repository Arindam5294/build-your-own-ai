# 39 Red team / fuzzing
A real adversarial fuzzer: it mutates a seed corpus (truncation, character
injection, structural corruption) and runs each input through a strict target while
collecting exception classes and failure rates.
Run: `python 39-redteam/main.py`
