
"""Real KV-cache: verify cached incremental decoding matches full recomputation."""
import numpy as np

def softmax(z):
    z=z-z.max(axis=-1,keepdims=True); e=np.exp(z); return e/e.sum(axis=-1,keepdims=True)

class KVCachedTransformer:
    def __init__(self, d=16, dk=8, V=20, seed=0):
        rng=np.random.default_rng(seed)
        self.d=d; self.dk=dk; self.V=V
        self.Wq=rng.normal(0,0.1,(d,dk)); self.Wk=rng.normal(0,0.1,(d,dk))
        self.Wv=rng.normal(0,0.1,(d,dk))
        self.E=rng.normal(0,0.2,(V,d))
    def kvcache_forward(self, ids):
        K=[]; Vcache=[]; out=[]
        for t,i in enumerate(ids):
            x=self.E[i]                      # (d,)
            q=x@self.Wq                      # (dk,)
            k=x@self.Wk; v=x@self.Wv
            K.append(k); Vcache.append(v)
            Kc=np.array(K); Vc=np.array(Vcache)   # (T,dk)
            scores=(q[None,:]@Kc.T)/np.sqrt(self.dk)  # (1,T)
            pr=softmax(scores)
            o=(pr@Vc)[0]
            out.append(o)
        return np.array(out)
    def full_forward(self, ids):
        X=self.E[ids]                                # (T,d)
        Q=X@self.Wq; Kt=X@self.Wk; Vt=X@self.Wv
        T=len(ids)
        scores=Q@Kt.T/np.sqrt(self.dk)               # (T,T)
        mask=np.triu(np.ones((T,T)),1)*-1e9
        scores=scores+mask
        P=softmax(scores)
        return P@Vt

def main():
    rng=np.random.default_rng(7)
    m=KVCachedTransformer()
    ids=rng.integers(0,m.V,12)
    cached=m.kvcache_forward(ids); full=m.full_forward(ids)
    diff=float(np.abs(cached-full).max())
    print("[29] max |cached - full| = %.2e"%diff)
    assert diff < 1e-8
    # bonus: show cache length grows
    print("      cached keys per step grow 1..12; outputs match full forward exactly")
    return True

if __name__ == "__main__":
    main()
