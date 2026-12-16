
"""Real PPO (clipped surrogate objective) on a contextual bandit, autodiff policy."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from meg import Tensor, softmax, relu

TRUE_REWARD = np.array([1.0, 5.0, 0.5])
BEST = int(np.argmax(TRUE_REWARD))

def collect(theta, B=32, seed=0):
    rng=np.random.default_rng(seed)
    p=softmax(theta).data
    acts=rng.choice(3, size=B, p=p)
    rewards=TRUE_REWARD[acts] + rng.normal(0,0.3,B)
    oldp=p[acts]
    return acts, rewards, oldp

def ppo_step(theta, acts, rewards, oldp, lr=0.3, eps=0.2):
    base=rewards.mean(); A=rewards-base
    onehot=np.eye(3)[acts]
    prob=softmax(theta)                          # (3,)
    pnew=(prob*Tensor(onehot)).sum(axis=1)       # (B,)
    rho=pnew/Tensor(oldp)
    clip_p=np.clip(rho.data,1-eps,1+eps)
    obj_un=rho*Tensor(A)
    obj_cl=Tensor(clip_p*A)
    mask=((A>0)&(rho.data<clip_p)) | ((A<0)&(rho.data>clip_p))
    loss=-(obj_un*Tensor(mask)+obj_cl*Tensor(~mask))
    theta.zero_grad() if theta.grad is not None else None
    theta.grad=None
    loss.backward()
    theta.data -= lr*theta.grad

def main():
    theta=Tensor(np.zeros(3))
    for it in range(120):
        acts,rewards,oldp = collect(theta, seed=1234+it)
        ppo_step(theta, acts, rewards, oldp)
    best=int(np.argmax(theta.data))
    print("[24] learned policy argmax = action %d (best=%d)"%(best,BEST))
    assert best==BEST
    print("      logits:", np.round(theta.data,2))
    return True

if __name__ == "__main__":
    main()
