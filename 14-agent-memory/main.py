
"""Persistent agent memory backed by sqlite3 + hashing bag-of-words embeddings."""
import sqlite3, numpy as np, re, os

DIM=64
def embed(text):
    v=np.zeros(DIM)
    for w in re.findall(r"\b[a-z']+\b", text.lower()):
        v[int(hash(w) % DIM)] += 1
    n=np.linalg.norm(v)
    return v/n if n else v

class Memory:
    def __init__(self, path=":memory:"):
        self.con=sqlite3.connect(path)
        self.con.execute("CREATE TABLE IF NOT EXISTS memory(id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT, vec BLOB, ts TEXT DEFAULT CURRENT_TIMESTAMP)")
        self.con.commit()
    def add(self, text):
        v=embed(text)
        cur=self.con.execute("INSERT INTO memory(text, vec) VALUES(?,?)",(text, v.astype(np.float32).tobytes()))
        self.con.commit(); return cur.lastrowid
    def recall(self, query, k=3):
        q=embed(query); scored=[]
        for mid, text, blob in self.con.execute("SELECT id, text, vec FROM memory"):
            v=np.frombuffer(blob,dtype=np.float32)
            sim=float(q@v)
            scored.append((sim, text))
        scored.sort(reverse=True)
        return [t for _,t in scored[:k]]
    def count(self): return self.con.execute("SELECT COUNT(*) FROM memory").fetchone()[0]

def main():
    path=os.path.join(os.path.dirname(__file__),"memory.sqlite")
    if os.path.exists(path): os.remove(path)
    mem=Memory(path)
    mem.add("Swanix prefers Rust for system tools")
    mem.add("The Q3 roadmap adds a mobile wallet")
    mem.add("Team standup moved to 9:30am IST")
    print("[14] stored", mem.count(), "memories")
    hits=mem.recall("what languages does Swanix like")
    print("      recall(topics) ->", [h[:30] for h in hits])
    assert hits[0].startswith("Swanix prefers")
    # persistence across reopen
    mem2=Memory(path)
    assert mem2.count()==3
    hits2=mem2.recall("mobile wallet")
    assert hits2[0].startswith("The Q3")
    os.remove(path)
    return True

if __name__ == "__main__":
    main()
