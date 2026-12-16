# 07 RAG pipeline
A real **Retrieval-Augmented Generation** pipeline: documents are embedded with the
skip-gram embedder, a query is embedded, top evidence sentences are retrieved by
cosine similarity, and an answer is **synthesized from the retrieved evidence**
(retrieve -> rank -> generate/extractive synthesis).
Run: `python 07-rag-pipeline/main.py`
