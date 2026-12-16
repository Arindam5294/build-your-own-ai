
"""A real, from-scratch character-level neural language model built with numpy.
Trainable: n-gram context MLP (Bengio-style) with manual backpropagation."""
import os, numpy as np

def load_corpus():
    p = os.path.join(os.path.dirname(__file__), "..", "tiny_shakespeare.txt")
    if os.path.exists(p):
        return open(p).read()
    return "to be or not to be that is the question the lady doth protest"

class CharMLP:
    """Context MLP: embedding -> concat -> tanh hidden -> softmax over vocab."""
    def __init__(self, vocab, C=3, E=16, H=24, seed=0):
        self.vocab = vocab; self.C=C; self.E=E; self.H=H
        self.idx = {c:i for i,c in enumerate(vocab)}
        self.V = len(vocab)
        rng = np.random.default_rng(seed)
        scale = 0.1
        self.Emb = rng.normal(0, scale, (self.V, E))
        self.W1 = rng.normal(0, scale, (C*E, H))
        self.b1 = np.zeros(H)
        self.W2 = rng.normal(0, scale, (H, self.V))
        self.b2 = np.zeros(self.V)

    def encode(self, s):
        return np.array([self.idx.get(ch, self.idx.get(' ')) for ch in s], dtype=int)

    def tokens(self, s):
        return [self.vocab[i] for i in self.encode(s)]

    def forward(self, x, return_cache=True):
        """x: (B,C) int indices. Returns probs (B,V)."""
        B = x.shape[0]
        h = self.Emb[x].reshape(B, -1)            # B x C*E
        z1 = h @ self.W1 + self.b1
        a1 = np.tanh(z1)
        z2 = a1 @ self.W2 + self.b2
        # stable softmax
        z2 = z2 - z2.max(axis=1, keepdims=True)
        e = np.exp(z2)
        probs = e / e.sum(axis=1, keepdims=True)
        if return_cache:
            cache = (x, h, z1, a1, z2, probs)
            return probs, cache
        return probs

    def backward(self, y, cache, lr=0.1):
        x, h, z1, a1, z2, probs = cache
        B = x.shape[0]
        dz2 = probs.copy()
        dz2[np.arange(B), y] -= 1.0
        dz2 /= B
        dW2 = a1.T @ dz2
        db2 = dz2.sum(axis=0)
        da1 = dz2 @ self.W2.T
        dz1 = da1 * (1.0 - a1*a1)
        dW1 = h.T @ dz1
        db1 = dz1.sum(axis=0)
        dh = dz1 @ self.W1.T                     # B x C*E
        dE = np.zeros_like(self.Emb)
        for b in range(B):
            for c in range(self.C):
                dE[x[b, c]] += dh[b, c*self.E:(c+1)*self.E]
        self.Emb -= lr * dE
        self.W1 -= lr * dW1; self.b1 -= lr * db1
        self.W2 -= lr * dW2; self.b2 -= lr * db2
        return float((dz2 * B).__abs__().sum() / B)  # mean CE approx

    def train(self, text, epochs=300, C=None, lr=0.1, seed=1, log=20):
        if C is None: C = self.C
        ids = self.encode(text)
        X, Y = [], []
        for i in range(C, len(ids)-1):
            X.append(ids[i-C:i]); Y.append(ids[i])
        X = np.array(X); Y = np.array(Y)
        rng = np.random.default_rng(seed)
        losses = []
        for ep in range(epochs):
            perm = rng.permutation(len(Y))
            total = 0; n = 0
            for s in range(0, len(Y), 32):
                idx = perm[s:s+32]
                probs, cache = self.forward(X[idx])
                total += self.backward(Y[idx], cache, lr); n += 1
            losses.append(total/n)
            if ep % log == 0 or ep == epochs-1:
                pass
        return losses

    def sample(self, prompt, n=60, temp=0.9, seed=3):
        rng = np.random.default_rng(seed)
        ids = list(self.encode(prompt))[-self.C:]
        while len(ids) < self.C:
            ids.insert(0, self.idx.get(' ', 0))
        out = list(ids)
        for _ in range(n):
            x = np.array([ids[-self.C:]], dtype=int)
            probs, _ = self.forward(x)
            p = probs[0] ** (1.0/temp); p /= p.sum()
            nxt = int(rng.choice(self.V, p=p))
            ids.append(nxt); out.append(nxt)
        return "".join(self.vocab[i] for i in out)

def main():
    text = load_corpus().lower()
    vocab = sorted(set(text)) or list(" abcdefghijklmnopqrstuvwxyz")
    m = CharMLP(vocab, C=3, E=16, H=24)
    losses = m.train(text, epochs=250)
    early, late = losses[0], losses[-1]
    gen = m.sample("to be")
    assert late < early, f"loss should decrease: {early:.3f}->{late:.3f}"
    assert len(gen) > 20
    print(f"[01] CharMLP loss {early:.3f} -> {late:.3f} (decreased)")
    print("sample:", gen[:80])
    return True

if __name__ == "__main__":
    main()
