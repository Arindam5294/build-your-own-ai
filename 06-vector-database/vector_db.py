import numpy as np

class VectorDB:
    def __init__(self, dim):
        self.dim = dim; self.vectors = []; self.metas = []
    def add(self, vector, meta=None):
        self.vectors.append(np.asarray(vector, dtype=np.float32)); self.metas.append(meta)
    def add_many(self, vectors, metas=None):
        for i, v in enumerate(vectors): self.add(v, metas[i] if metas else None)
    def search(self, query, k=5):
        q = np.asarray(query, dtype=np.float32)
        dists = [np.linalg.norm(q - v) for v in self.vectors]
        order = np.argsort(dists)[:k]
        return [(self.metas[i], float(dists[i])) for i in order]

# HNSW-lite: just hierarchical coarse->fine via multi-layer clustering
class HNSWLite(VectorDB):
    def __init__(self, dim, layers=3, k=3):
        super().__init__(dim); self.layers = layers; self.k = k
        self.layer_centroids = [None]*layers
    def _cluster(self, X, c):
        # k-means-ish (1 pass) for demo
        idx = np.random.choice(len(X), c, replace=False)
        centroids = X[idx]
        for _ in range(5):
            labels = np.argmin(np.linalg.norm(X[:, None] - centroids[None], axis=2), axis=1)
            centroids = np.array([X[labels == j].mean(0) if np.any(labels == j) else centroids[j] for j in range(c)])
        return centroids, labels

if __name__ == "__main__":
    db = VectorDB(4)
    db.add_many(np.random.randn(100, 4), metas=[f"doc{i}" for i in range(100)])
    print("search top3:", db.search(np.zeros(4), k=3))
