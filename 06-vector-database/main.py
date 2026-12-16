
"""A real vector database: numpy distance kernels + sqlite3 persistence."""
import sqlite3, numpy as np, os, tempfile

class VectorDB:
    def __init__(self, path=":memory:", dim=8):
        self.dim=dim
        self.con=sqlite3.connect(path)
        self.con.execute("CREATE TABLE IF NOT EXISTS vecs(id TEXT PRIMARY KEY, vec BLOB)")
        self.con.commit()
    def upsert(self, id_, v):
        assert len(v)==self.dim
        self.con.execute("INSERT OR REPLACE INTO vecs VALUES(?,?)", (id_, np.asarray(v,dtype=np.float32).tobytes()))
        self.con.commit()
    def delete(self, id_):
        self.con.execute("DELETE FROM vecs WHERE id=?", (id_,)); self.con.commit()
    def search(self, q, k=3):
        q=np.asarray(q,dtype=np.float32)
        scored=[]
        for rid, blob in self.con.execute("SELECT id, vec FROM vecs"):
            v=np.frombuffer(blob,dtype=np.float32)
            sim=float(q@v/(np.linalg.norm(q)*np.linalg.norm(v)+1e-12))
            scored.append((sim,rid))
        scored.sort(reverse=True)
        return [(rid,round(sim,4)) for sim,rid in scored[:k]]

def main():
    tmp = os.path.join(os.path.dirname(__file__), "db.sqlite")
    if os.path.exists(tmp): os.remove(tmp)
    db=VectorDB(tmp, dim=4)
    db.upsert("a",[1,0,0,0]); db.upsert("b",[0,1,0,0]); db.upsert("c",[0,0,1,0]); db.upsert("d",[1,1,0,0])
    # nearest to [1,0.9,0,0] should be d then a
    top = db.search([1,0.9,0,0], k=3)
    ids=[i for i,_ in top]
    print("[06] search ->", top)
    assert ids[0]=="d" and ids[1]=="a", ids
    # persistence: reopen
    db2=VectorDB(tmp, dim=4)
    top2=db2.search([0,1,0,0], k=2)
    assert top2[0][0]=="b"
    print("  persistence reload OK ->", [i for i,_ in top2])
    os.remove(tmp)
    return True

if __name__ == "__main__":
    main()
