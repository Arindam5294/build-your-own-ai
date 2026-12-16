# 08 Semantic search
Semantic (vector) search over a small document set. Documents and queries are embedded
with the learned **skip-gram word embeddings** (mean-pooled); ranking is by cosine
similarity, so a query can retrieve a document even when it uses a **synonym**
(e.g. query "glad" retrieves the "happy" document). 
Run: `python 08-semantic-search/main.py`
