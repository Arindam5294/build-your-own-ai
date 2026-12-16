
"""Real gated top-k Mixture-of-Experts with a learned routing classifier."""
import numpy as np

def sigmoid(z): return 1/(1+np.exp(-z))

def expert0(x): return 2.0*x     # best for x<0
def expert1(x): return -x        # best for x>=0
def target(x): return 2.0*x if x<0 else -x

class Router:
    def __init__(self, seed=0):
        rng=np.random.default_rng(seed)
        self.w=rng.normal(0,0.5); self.b=0.0
    def prob1(self, x): return sigmoid(self.w*x+self.b)
    def train(self, xs, labels, lr=1.0, epochs=300):
        xs=np.array(xs,float); labels=np.array(labels,float)
        for _ in range(epochs):
            p=self.prob1(xs); err=p-labels
            self.w-=lr*(err*xs).mean(); self.b-=lr*err.mean()
    def gate(self, x):
        return self.prob1(x)

class MoE:
    def __init__(self):
        self.router=Router()
        self.experts=[expert0, expert1]
    def forward(self, x, topk=2):
        g=self.router.gate(x)               # p(expert1)
        scores=np.array([1-g, g])           # soft gate probs
        k=min(topk,len(scores))
        top_idx=np.argsort(scores)[-k:]
        w=scores[top_idx]; w=w/w.sum()
        out=sum(w[i]*self.experts[idx](x) for i,idx in enumerate(top_idx))
        return out, top_idx

def main():
    xs=np.linspace(-5,5,400)
    labels=(xs>=0).astype(float)   # expert1 correct for x>=0
    moe=MoE(); moe.router.train(xs, labels, epochs=500)
    preds=moe.router.prob1(xs)>0.5
    acc=(preds==labels).mean()
    print("[32] router gating accuracy=%.3f"%(acc))
    assert acc > 0.98
    errs=[abs(moe.forward(x)[0]-target(x)) for x in [-4,-2,2,4]]
    print("      MoE prediction errors on test pts:", [round(e,3) for e in errs])
    assert max(errs) < 0.2
    return True

if __name__ == "__main__":
    main()
