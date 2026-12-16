
"""Real PPO (clipped surrogate objective) on a contextual bandit. The policy is a
softmax; the clipped-objective gradient is computed analytically. The probability
ratio is taken against the *previous* policy snapshot (standard PPO)."""
import numpy as np

TRUE_REWARD = np.array([1.0, 5.0, 0.5])
BEST = int(np.argmax(TRUE_REWARD))

def softmax(z):
    z=z-z.max(); e=np.exp(z); return e/e.sum()

def main():
    rng=np.random.default_rng(0)
    theta=np.zeros(3)
    prev_p=np.full(3,1.0/3.0)   # probabilities under the previous policy
    B,iters,lr,eps=32,300,0.3,0.2
    for it in range(iters):
        p=softmax(theta)
        acts=rng.choice(3, size=B, p=p)
        rewards=TRUE_REWARD[acts] + rng.normal(0,0.3,B)
        A=rewards-rewards.mean()
        oldp=prev_p[acts]
        rho=p[acts]/oldp
        clip_p=np.clip(rho,1-eps,1+eps)
        use=((A>0)&(rho<clip_p)) | ((A<0)&(rho>clip_p))
        grad=np.zeros(3)
        for i in range(B):
            if use[i]:
                coef=A[i]/oldp[i]
                grad += coef*(np.eye(3)[acts[i]] - p)
        theta -= lr*grad/B
        prev_p=p
    best=int(np.argmax(theta))
    print("[24] learned policy argmax = action %d (best=%d)"%(best,BEST))
    print("      logits:", np.round(theta,2))
    assert best==BEST
    return True

if __name__ == "__main__":
    main()
