
"""CLIP-style two-tower vision-language model trained with contrastive (InfoNCE) loss."""
import os,sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from meg import Tensor, relu, softmax, cross_entropy

VOCAB=["cat","dog","car","image","of","a","the","red","fast"]
def text_vec(text):
    v=np.zeros(len(VOCAB))
    for w in text.lower().split():
        if w in VOCAB: v[VOCAB.index(w)]+=1
    return v/np.linalg.norm(v) if v.any() else v

def make_data(n=180, seed=0):
    rng=np.random.default_rng(seed); imgs=[]; txts=[]; labels=[]
    words={0:"cat",1:"dog",2:"car"}
    for i in range(n):
        lbl=i%3
        im=np.zeros((8,8))
        r,c = (1,1) if lbl==0 else (6,1) if lbl==1 else (1,6)
        im[r:r+2,c:c+2]=1.0
        im+=rng.normal(0,0.15,im.shape)
        imgs.append(im.flatten())
        txts.append(text_vec(f"an image of a {words[lbl]} {['red','fast','small'][lbl]}"))
        labels.append(lbl)
    return np.array(imgs), np.array(txts), np.array(labels)

class TwoTower:
    def __init__(s, di=64, dt=len(VOCAB), dim=16, seed=0):
        rng=np.random.default_rng(seed)
        s.Wi=Tensor(rng.normal(0,0.4,(di,dim))); s.bi=Tensor(np.zeros(dim))
        s.Wt=Tensor(rng.normal(0,0.4,(dt,dim))); s.bt=Tensor(np.zeros(dim))
        s.params=[s.Wi,s.bi,s.Wt,s.bt]
    def img_emb(s,X): return relu(Tensor(X)@s.Wi+s.bi)
    def txt_emb(s,Y): return relu(Tensor(Y)@s.Wt+s.bt)
    def logits(s,X,Y,tau=1.0):
        a=s.img_emb(X); b=s.txt_emb(Y)
        sim=(a@b.T)/tau
        return sim

def main():
    X,Y,labels=make_data(); split=int(0.8*len(labels))
    Xtr,Ytr,Xte,Yte=X[:split],Y[:split],X[split:],Y[split:]
    m=TwoTower(); rng=np.random.default_rng(0); B=32
    for it in range(400):
        idx=rng.choice(len(Xtr),B,replace=False)
        logits=m.logits(Xtr[idx],Ytr[idx])
        targets=np.arange(B)
        loss=cross_entropy(logits,targets)
        for p in m.params: p.grad=None
        loss.backward()
        for p in m.params: p.data-=0.2*p.grad
    sim=m.logits(Xte,Yte).data
    pred=np.argmax(sim,axis=1)   # nearest text for each image
    # retrieval accuracy: image i should match its own text (diagonal)
    acc=(pred==np.arange(len(Yte))).mean()
    print("[52] VLM image->text retrieval accuracy=%.3f"%(acc))
    assert acc>0.7
    return True

if __name__=="__main__": main()
