
"""Video captioning: frame-sequence encoder (mean pooling) -> caption classifier (MLP)."""
import os,sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from meg import Tensor, relu, cross_entropy

def make_videos(n=200, seed=0):
    rng=np.random.default_rng(seed); X=[]; y=[]
    for i in range(n):
        frames=[]
        if i%2==0:  # "bird" videos: bright top-left
            for _ in range(6):
                f=np.zeros((8,8)); f[:3,:3]=1.0
                frames.append(f.flatten())
            y.append(0)
        else:        # "dog" videos: bright bottom-right
            for _ in range(6):
                f=np.zeros((8,8)); f[5:,5:]=1.0
                frames.append(f.flatten())
            y.append(1)
        X.append(np.mean(frames,axis=0)+rng.normal(0,0.1,64))
    return np.array(X), np.array(y)

class CaptionNet:
    def __init__(s, seed=0):
        rng=np.random.default_rng(seed)
        s.W1=Tensor(rng.normal(0,0.5,(64,32))); s.b1=Tensor(np.zeros(32))
        s.W2=Tensor(rng.normal(0,0.5,(32,2))); s.b2=Tensor(np.zeros(2))
        s.params=[s.W1,s.b1,s.W2,s.b2]
    def logits(s,X): return relu(Tensor(X)@s.W1+s.b1)@s.W2+s.b2

def run(X,y,epochs=200,lr=0.3,seed=0):
    m=CaptionNet(seed=seed); rng=np.random.default_rng(seed)
    idx=np.arange(len(y))
    for ep in range(epochs):
        rng.shuffle(idx)
        for s in range(0,len(y),64):
            b=idx[s:s+64]; loss=cross_entropy(m.logits(X[b]), y[b])
            for p in m.params: p.grad=None
            loss.backward()
            for p in m.params: p.data-=lr*p.grad
    return m

def main():
    X,y=make_videos(); split=int(0.8*len(y))
    Xtr,ytr,Xte,yte=X[:split],y[:split],X[split:],y[split:]
    m=run(Xtr,ytr)
    acc=((np.argmax(m.logits(Xte).data,axis=1)==yte).mean())
    label=("bird" if np.argmax(m.logits(Xte[:1]).data[0])==0 else "dog")
    print("[51] caption accuracy=%.3f (%d held-out videos)"%(acc,len(yte)))
    assert acc>0.8
    print("      sample caption for first held-out video -> '%s'"%label)
    return True

if __name__=="__main__": main()
