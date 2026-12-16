import numpy as np

class KVCache:
    def __init__(self):
        self.k = []
        self.v = []
    def update(self, new_k, new_v):
        self.k.append(new_k); self.v.append(new_v)
        if len(self.k) == 1:
            return new_k, new_v
        # concat on seq axis (axis=1 for (batch, seq, dim))
        return np.concatenate(self.k, axis=1), np.concatenate(self.v, axis=1)
    def clear(self):
        self.k = []; self.v = []

def generate(model, prompt, n_tokens=5, cache=None):
    cache = cache or KVCache()
    out = list(prompt)
    for _ in range(n_tokens):
        k, v = model.compute_kv(np.array([out[-1]]))
        full_k, full_v = cache.update(k, v)
        logits = model.decode(full_k, full_v, np.array(out))
        nxt = int(np.argmax(logits[-1])); out.append(nxt)
    return out

class MockModel:
    def compute_kv(self, x):
        # return (1, 1, d) shaped
        return x.reshape(1, 1, -1), x.reshape(1, 1, -1)
    def decode(self, k, v, x):
        return np.linspace(0, 1, 10).reshape(1, 10)

if __name__ == "__main__":
    print("kv-generate:", generate(MockModel(), [0, 0, 0]))
