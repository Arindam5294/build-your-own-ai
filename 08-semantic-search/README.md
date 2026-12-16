# 08 Semantic search
Semantic search built on **TF-IDF vector retrieval with synonym-based query
expansion** (a classic semantic-IR technique). A small bundled thesaurus expands a
query with related terms (e.g. "glad" → happy/cheerful/smile), so documents are
retrieved even without literal keyword overlap. Deterministic and explainable.
Run: `python 08-semantic-search/main.py`
