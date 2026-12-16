
"""A GPT-2-style small decoder-only causal language model built from scratch with
numpy + the shared meg.py autodiff engine: pre-norm blocks, GELU, learned position
embeddings, Tie-free LM head. Trained on tiny-Shakespeare, then generates text."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from meg import Tensor, gelu, softmax, layernorm, cross_entropy

def load_corpus():
    p = os.path.join(os.path.dirname(__file__), "..", "tiny_shakespeare.txt")
    return open(p).read() if os.path.exists(p) else "to be or not to be that is the question"

class GPT2Small:
    def __init__(self, V, d=32, H=4, layers=3, T=24, seed=0):
        self.V=V; self.d=d; self.H=H; self.T=T
        rng = np.random.default_rng(seed)
        def P(*shape, scale=0.06):
            return Tensor(rng.normal(0, scale, shape))
        self.wte = P(V, d); self.wpe = P(T, d)
        self.params = [self.wte, self.wpe]
        self.blocks = []
        for _ in range(layers):
            blk=[]
            for tag in ["q","k","v","o"]:
                blk += [P(d,d), Tensor(np.zeros(d))]
            blk += [Tensor(np.ones(d)), Tensor(np.zeros(d))]
            blk += [P(d,4*d), Tensor(np.zeros(4*d)), P(4*d,d), Tensor(np.zeros(d))]
            blk += [Tensor(np.ones(d)), Tensor(np.zeros(d))]
            self.blocks.append(blk); self.params += blk
        self.lnfg=Tensor(np.ones(d)); self.lnfb=Tensor(np.zeros(d))
        self.head=P(d, V); self.params += [self.lnfg, self.lnfb, self.head]
        self.mask_base={}

    def forward(self, ids):
        B,L = ids.shape; d,H = self.d, self.H
        x = self.wte[ids] + Tensor(np.broadcast_to(self.wpe.data[:L],(B,L,d)))
        if L not in self.mask_base:
            m=np.zeros((L,L)); m[np.triu_indices(L,1)] = -1e9
            self.mask_base[L]=m
        maskT = Tensor(np.broadcast_to(self.mask_base[L],(B*H,L,L)))
        for blk in self.blocks:
            Wq,bq,Wk,bk,Wv,bv,Wo,bo,ln1g,ln1b,Wf,bf,W2,b2,ln2g,ln2b = blk
            h1 = layernorm(x, ln1g, ln1b)
            q=(h1@Wq+bq).reshape(B,L,H,d//H).permute(0,2,1,3).reshape(B*H,L,d//H)
            k=(h1@Wk+bk).reshape(B,L,H,d//H).permute(0,2,1,3).reshape(B*H,L,d//H)
            v=(h1@Wv+bv).reshape(B,L,H,d//H).permute(0,2,1,3).reshape(B*H,L,d//H)
            score=(q@k.permute(0,2,1))/np.sqrt(d//H)+maskT
            attn=softmax(score,-1)
            ctx=(attn@v).reshape(B,H,L,d//H).permute(0,2,1,3).reshape(B,L,d)
            x = x + (ctx@Wo+bo)
            h2 = layernorm(x, ln2g, ln2b)
            x = x + (gelu(h2@Wf+bf) @ W2 + b2)
        final = layernorm(x, self.lnfg, self.lnfb)
        return final @ self.head

    def train(self, text, epochs=120, bs=16, T=24, lr=0.2, seed=2):
        vocab=sorted(set(text)); stoi={c:i for i,c in enumerate(vocab)}
        ids=np.array([stoi[c] for c in text], dtype=int)
        rng=np.random.default_rng(seed); losses=[]
        for ep in range(epochs):
            starts=rng.integers(0,len(ids)-T-1,bs)
            X=np.stack([ids[s:s+T] for s in starts]); Y=np.stack([ids[s+1:s+T+1] for s in starts])
            logits=self.forward(X)
            loss=cross_entropy(logits.reshape(-1,self.V), Y.ravel())
            for prm in self.params: prm.grad=None
            loss.backward()
            for prm in self.params:
                if prm.grad is not None: prm.data -= lr*prm.grad
            losses.append(float(loss.data))
        return losses, stoi, vocab

    def generate(self, text, stoi, vocab, prompt="to be", n=40, topk=5, seed=3, T=24):
        rng=np.random.default_rng(seed)
        ids=[stoi[c] for c in prompt[-self.T:]]
        for _ in range(n):
            logits=self.forward(np.array([ids[-self.T:]],dtype=int)).data[0,-1]
            k=min(topk,self.V); idx=np.argsort(logits)[-k:]
            p=np.exp(logits[idx]-logits[idx].max()); p/=p.sum()
            ids.append(int(idx[rng.choice(k,p=p)]))
        return "".join(vocab[i] for i in ids)

def main():
    text=load_corpus().lower(); vocab=sorted(set(text))
    m=GPT2Small(len(vocab), d=32, H=4, layers=2, T=24, seed=0)
    losses, stoi, v = m.train(text, epochs=100, bs=16, T=24, lr=0.2)
    assert losses[-1] < losses[0]
    s = m.generate(text, stoi, v, prompt="to be", n=40)
    assert len(s) >= 40
    print(f"[04] GPT2Small(d=32) loss {losses[0]:.4f} -> {losses[-1]:.4f}")
    print("generated:", repr(s[:60]))
    return True

if __name__ == "__main__":
    main()
