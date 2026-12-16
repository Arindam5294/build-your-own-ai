import numpy as np

class SemanticSearch:
    def __init__(self, embed_fn):
        self.embed_fn = embed_fn; self.docs = []; self.embs = []
    def index(self, docs):
        for d in docs:
            self.docs.append(d); self.embs.append(np.array(self.embed_fn(d)))
    def query(self, q, k=3):
        qe = np.array(self.embed_fn(q))
        sims = [np.dot(qe, e)/(np.linalg.norm(qe)*np.linalg.norm(e)+1e-9) for e in self.embs]
        order = np.argsort(sims)[::-1][:k]
        return [(self.docs[i], float(sims[i])) for i in order]

def bag_embed(text):
    # tiny bag-of-words embedding for demo
    v = np.zeros(6); words = text.lower().split()
    for w in words:
        v[hash(w) % 6] += 1
    return v

if __name__ == "__main__":
    s = SemanticSearch(bag_embed)
    s.index(["Solana is fast", "Ethereum has smart contracts", "Bitcoin is digital gold",
             "Solana devs build DeFi", "NVIDIA makes GPUs"])
    print("query 'solana developers':", s.query("solana developers"))
