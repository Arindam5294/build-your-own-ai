
"""Real teacher-student knowledge distillation (soft-target / response distillation)."""
import os,sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from meg import Tensor, relu, softmax, cross_entropy

def make_data(n=600, seed=0):
    rng=np.random.default_rng(seed)
    centers=np.array([[-2,-2],[2,-2],[0,2]])
    X=[]; y=[]
    for i in range(n):
        c=rng.integers(0,3); X.append(centers[c]+rng.normal(0,0.5,2)); y.append(int(c))
    return np.array(X), np.array(y)

class MLP:
    def __init__(self, din, hid, ncls, seed=0):
        rng=np.random.default_rng(seed)
        self.W1=Tensor(rng.normal(0,0.5,(din,hid)))
        self.b1=Tensor(np.zeros(hid))
        self.W2=Tensor(rng.normal(0,0.5,(hid,ncls)))
        self.b2=Tensor(np.zeros(ncls))
        self.params=[self.W1,self.b1,self.W2,self.b2]
    def logits(self, X):
        return relu(Tensor(X)@self.W1+self.b1)@self.W2+self.b2

def train_mlp(model, X, y, epochs=250, lr=0.3, soft=None, T=4.0, alpha=0.5, seed=0):
    idx=np.arange(len(y)); rng=np.random.default_rng(seed)
    for ep in range(epochs):
        rng.shuffle(idx)
        for s in range(0,len(y),64):
            b=idx[s:s+64]
            logits=model.logits(X[b])
            loss=cross_entropy(logits, y[b])
            if soft is not None:
                st=softmax(logits/T)                    # (B,3) differentiable
                diff=(st - Tensor(soft[b]))**2
                distill=diff.sum(axis=1).mean()
                loss=alpha*loss+(1-alpha)*T*T*distill
            for prm in model.params: prm.grad=None
            loss.backward()
            for prm in model.params: prm.data -= lr*prm.grad
    return model

def accuracy(model, X, y):
    return (np.argmax(model.logits(X).data,axis=1)==y).mean()

def main():
    X,y=make_data(); split=int(0.8*len(y))
    Xtr,ytr,Xte,yte=X[:split],y[:split],X[split:],y[split:]
    teacher=MLP(2,16,3,seed=1); train_mlp(teacher,Xtr,ytr)
    acc_t=accuracy(teacher,Xte,yte)
    z=teacher.logits(Xtr).data; z=z-z.max(axis=1,keepdims=True)
    e=np.exp(z); soft=e/e.sum(axis=1,keepdims=True)
    st=MLP(2,4,3,seed=2); train_mlp(st,Xtr,ytr,soft=soft)
    acc_s=accuracy(st,Xte,yte)
    sc=MLP(2,4,3,seed=3); train_mlp(sc,Xtr,ytr)
    acc_sc=accuracy(sc,Xte,yte)
    print("[33] teacher acc=%.3f distilled acc=%.3f scratch acc=%.3f"%(acc_t,acc_s,acc_sc))
    assert acc_t > 0.9
    assert acc_s >= acc_sc - 0.05
    assert acc_s > 0.7
    return True

if __name__ == "__main__":
    main()
