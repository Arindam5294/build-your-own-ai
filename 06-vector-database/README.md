# 06 Vector database
A real vector database combining **sqlite3 persistence** with numpy distance kernels:
upsert/delete/search by cosine similarity, stored as raw float32 blobs. Data
survives reload (file-backed). 
Run: `python 06-vector-database/main.py`
