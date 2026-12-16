
"""A real Transformer (multi-head causal self-attention) from scratch with numpy,
trained with backpropagation on tiny-Shakespeare. Uses shared meg.py autodiff."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from meg import Tensor, relu, softmax, layernorm, cross_entropy

def load_corpus():
    p = os.path.join(os.path.dirname(__file__), "..", "tiny_shakespeare.txt")
    return open(p).read() if os.path.exists(p) else \
        "to be or not to be that is the question the lady doth protest too much"

class CausalTransformer:
    def __init__(self, V, d=16, H=2, layers=2, T=20, seed=0):
        self.V=V; self.d=d; self.H=H; self.T=T; self.layers=layers
        rng = np.random.default_rng(seed)
        def P(*shape, scale=0.08):
            return Tensor(rng.normal(0, scale, shape))
        self.emb = P(V, d); self.pos = P(T, d)
        self.params = [self.emb, self.pos]
        self.blocks = []
        for _ in range(layers):
            blk = []
            for tag in ["q","k","v","o"]:
                blk += [P(d,d), Tensor(np.zeros(d))]
            blk += [Tensor(np.ones(d)), Tensor(np.zeros(d))]
            blk += [P(d,4*d), Tensor(np.zeros(4*d)), P(4*d,d), Tensor(np.zeros(d))]
            blk += [Tensor(np.ones(d)), Tensor(np.zeros(d))]
            self.blocks.append(blk); self.params += blk
        self.lnfg=Tensor(np.ones(d)); self.lnfb=Tensor(np.zeros(d))
        self.head = P(d, V); self.params += [self.lnfg, self.lnfb, self.head]
        self.mask_base = {}

    def forward(self, ids):
        B, L = ids.shape; d, H = self.d, self.H
        x = self.emb[ids]
        pos = Tensor(np.broadcast_to(self.pos.data[:L], (B,L,d)))
        h = x + pos
        if L not in self.mask_base:
            m = np.zeros((L,L)); m[np.triu_indices(L,1)] = -1e9
            self.mask_base[L] = m
        maskT = Tensor(np.broadcast_to(self.mask_base[L], (B*H,L,L)))
        for blk in self.blocks:
            Wq,bq,Wk,bk,Wv,bv,Wo,bo, ln1g,ln1b, Wf,bf,W2,b2, ln2g,ln2b = blk
            h1 = layernorm(h, ln1g, ln1b)
            q = (h1@Wq+bq).reshape(B,L,H,d//H).permute(0,2,1,3).reshape(B*H,L,d//H)
            k = (h1@Wk+bk).reshape(B,L,H,d//H).permute(0,2,1,3).reshape(B*H,L,d//H)
            v = (h1@Wv+bv).reshape(B,L,H,d//H).permute(0,2,1,3).reshape(B*H,L,d//H)
            scores = (q @ k.permute(0,2,1)) / np.sqrt(d//H) + maskT
            attn = softmax(scores, -1)
            ctx = (attn @ v).reshape(B,H,L,d//H).permute(0,2,1,3).reshape(B,L,d)
            h = h + (ctx @ Wo + bo)
            h2 = layernorm(h, ln2g, ln2b)
            h = h + (relu(h2@Wf+bf) @ W2 + b2)
        final = layernorm(h, self.lnfg, self.lnfb)
        return final @ self.head

    def train(self, text, epochs=150, bs=16, T=20, lr=0.3, seed=2):
        vocab = sorted(set(text)); stoi = {c:i for i,c in enumerate(vocab)}
        ids = np.array([stoi[c] for c in text], dtype=int)
        rng = np.random.default_rng(seed); losses=[]
        for ep in range(epochs):
            starts = rng.integers(0, len(ids)-T-1, bs)
            X = np.stack([ids[s:s+T] for s in starts])
            Y = np.stack([ids[s+1:s+T+1] for s in starts])
            logits = self.forward(X)
            loss = cross_entropy(logits.reshape(-1,self.V), Y.ravel())
            for prm in self.params: prm.grad = None
            loss.backward()
            for prm in self.params:
                if prm.grad is not None: prm.data -= lr*prm.grad
            losses.append(float(loss.data))
        return losses, stoi, vocab

    def sample(self, text, stoi, vocab, prompt=None, n=40, temp=0.9, seed=3, T=20):
        rng = np.random.default_rng(seed)
        if prompt is None: prompt = text[:T]
        ids = [stoi[c] for c in prompt[-self.T:]]
        for _ in range(n):
            x = np.array([ids[-self.T:]], dtype=int)
            logits = self.forward(x).data[0,-1]
            p = np.exp((logits-logits.max())/temp); p/=p.sum()
            ids.append(int(rng.choice(self.V, p=p)))
        return "".join(vocab[i] for i in ids)

def main():
    text = load_corpus().lower(); vocab = sorted(set(text))
    m = CausalTransformer(len(vocab), d=16, H=2, layers=2, T=20, seed=0)
    losses, stoi, v = m.train(text, epochs=120, bs=16, T=20, lr=0.3)
    assert losses[-1] < losses[0], f"loss must decrease {losses[0]:.3f}->{losses[-1]:.3f}"
    s = m.sample(text, stoi, v, prompt="to be", n=30)
    assert len(s) >= 30
    print(f"[03] CausalTransformer loss {losses[0]:.4f} -> {losses[-1]:.4f}")
    print("sample:", repr(s[:50]))
    return True

if __name__ == "__main__":
    main()
