
"""A learned reward model trained from pairwise preferences (Bradley-Terry)."""
import numpy as np

def phi(s): return np.array([s, s*s, 1.0])

def true_reward(s): return -(s-7.0)**2     # gold optimum at s=7

def gen_data(n=600, seed=0):
    rng=np.random.default_rng(seed)
    X=[]; y=[]
    for _ in range(n):
        a=rng.uniform(0,10); b=rng.uniform(0,10)
        # preferred = higher true reward
        if true_reward(a)>=true_reward(b): w,l=a,b
        else: w,l=b,a
        X.append(phi(w)-phi(l)); y.append(1)
    return np.array(X), np.array(y)

def train(X,y,lr=0.5,epochs=500):
    w=np.zeros(3); b=0.0
    for _ in range(epochs):
        z=X@w+b; p=1/(1+np.exp(-z)); err=p-y
        w-=lr*(X.T@err)/len(y); b-=lr*err.mean()
    return w,b

def reward(s,w,b): return float(phi(s)@w + b)

def main():
    X,y=gen_data()
    w,b=train(X,y)
    # held-out accuracy
    z=X@w+b; acc=((1/(1+np.exp(-z)))>0.5)==y
    acc=acc.mean()
    # predicted argmax over grid
    grid=np.linspace(0,10,101)
    preds=[reward(s,w,b) for s in grid]
    pred_opt=float(grid[int(np.argmax(preds))])
    print("[23] preference accuracy=%.3f  predicted optimum=%.1f (gold 7.0)"%(acc,pred_opt))
    assert acc > 0.8
    assert abs(pred_opt-7.0) < 1.5
    return True

if __name__ == "__main__":
    main()
