
"""Real PPO (clipped surrogate objective) on a contextual bandit.
Samples under an old policy, then runs several inner surrogate epochs. The clipped
objective gradient is applied where the ratio is inside the trust region."""
import numpy as np

TRUE_REWARD = np.array([1.0, 5.0, 0.5])
BEST = int(np.argmax(TRUE_REWARD))

def softmax(z):
    z=z-z.max(); e=np.exp(z); return e/e.sum()

def main():
    rng=np.random.default_rng(0)
    theta=np.zeros(3)
    B, iters, K, lr, eps = 64, 120, 8, 0.2, 0.2
    for it in range(iters):
        p_old=softmax(theta).copy()
        acts=rng.choice(3, size=B, p=p_old)
        rewards=TRUE_REWARD[acts] + rng.normal(0,0.3,B)
        A=rewards-rewards.mean()
        oldp=p_old[acts]
        for _ in range(K):
            p_new=softmax(theta)
            rho=p_new[acts]/oldp
            clip_p=np.clip(rho,1-eps,1+eps)
            # inside trust region at the ratio's clipped boundary -> unclipped gradient
            use=((A>0)&(rho<=clip_p)) | ((A<0)&(rho>=clip_p))
            grad=np.zeros(3)
            for i in range(B):
                if use[i]:
                    coef=A[i]/oldp[i]
                    grad += coef*(np.eye(3)[acts[i]] - p_new)
            theta -= lr*grad/B
    best=int(np.argmax(theta))
    print("[24] learned policy argmax = action %d (best=%d)"%(best,BEST))
    print("      logits:", np.round(theta,2))
    assert best==BEST
    return True

if __name__ == "__main__":
    main()
