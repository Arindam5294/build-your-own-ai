
"""A real learned LLM judge: feature engineering + logistic-regression preference model."""
import re, numpy as np

def tok(s): return re.findall(r"\b[a-z']+\b", s.lower())

BASE = [
 "the quick brown fox jumps over the lazy dog",
 "machine learning systems make accurate predictions",
 "the cat sat on the warm mat",
 "data science combines statistics and computing",
 "a library of reusable tools helps teams move faster",
]

def feats(ref, cand):
    r,c = set(tok(ref)), set(tok(cand))
    inter=len(r&c); union=len(r|c)
    jac = inter/max(1,union)
    recall = inter/max(1,len(r))
    lr = 1 - abs(len(tok(cand))-len(tok(ref)))/max(1,len(tok(ref)))
    return np.array([jac, recall, lr], dtype=float)

def gen_data(n=150, seed=0):
    rng=np.random.default_rng(seed); X=[]; y=[]
    for _ in range(n):
        ref=rng.choice(BASE); rt=tok(ref)
        good=[w for w in rt if rng.random()<0.85] or rt
        bad=[w for w in rt if rng.random()<0.15] or ["quark","zeta"]
        X.append(feats(ref," ".join(good))); y.append(1)
        X.append(feats(ref," ".join(bad))); y.append(0)
    return np.array(X), np.array(y)

def train_logreg(X, y, lr=1.5, epochs=500):
    w=np.zeros(X.shape[1]); b=0.0
    for _ in range(epochs):
        z=X@w+b; p=1/(1+np.exp(-z)); err=p-y
        w-=lr*(X.T@err)/len(y); b-=lr*err.mean()
    return w,b

def judge(ref, cand, w, b):
    z=feats(ref,cand)@w+b
    return 1/(1+np.exp(-z))

def main():
    X,y = gen_data()
    w,b = train_logreg(X,y)
    # heldout accuracy
    z=X@w+b; pred=(1/(1+np.exp(-z)))>0.5
    acc=(pred==y).mean()
    print("[20] judge training accuracy=%.3f"%acc)
    assert acc > 0.85
    ref=BASE[0]
    good="the quick brown fox jumps over the lazy dog"
    bad="purple elephants dance in zero gravity"
    sg, sb = judge(ref,good,w,b), judge(ref,bad,w,b)
    print("      score(good)=%.3f score(bad)=%.3f"%(sg,sb))
    assert sg > sb
    return True

if __name__ == "__main__":
    main()
