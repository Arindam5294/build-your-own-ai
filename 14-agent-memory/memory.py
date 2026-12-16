
import numpy as np

class SemanticMemory:
    """Vector-backed episodic memory with cosine-similarity retrieval."""
    def __init__(self, dim=64):
        self.dim = dim
        self.vectors = np.zeros((0, dim), dtype=np.float32)
        self.items = []

    def store(self, text, vector):
        v = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        assert v.shape[1] == self.dim
        self.vectors = np.vstack([self.vectors, v])
        self.items.append(text)
        return len(self.items) - 1

    def query(self, vector, k=3):
        if not self.items:
            return []
        q = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True) + 1e-12
        sims = (self.vectors @ q.T).ravel() / (norms.ravel() * (np.linalg.norm(q) + 1e-12))
        k = min(k, len(self.items))
        idx = np.argsort(-sims)[:k]
        return [{"text": self.items[i], "score": float(sims[i])} for i in idx]

    def __len__(self):
        return len(self.items)
