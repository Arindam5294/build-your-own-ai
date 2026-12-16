
"""Real PPO (clipped surrogate objective) on a contextual bandit.
The gradient of the clipped objective is computed analytically for a softmax policy."""
import numpy as np

TRUE_REWARD = np.array([1.0, 5.0, 0.5])
BEST = int(np.argmax(TRUE_REWARD))

def softmax(z):
    z=z-z.max(); e=np.exp(z); return e/e.sum()

def ppo_train(iters=150, B=32, lr=0.4, eps=0.2, seed=10):
    rng=np.random.default_rng(seed)
    theta=np.zeros(3)
    for it in range(iters):
        p=softmax(theta)
        acts=rng.choice(3, size=B, p=p)
        rewards=TRUE_REWARD[acts] + rng.normal(0,0.3,B)
        A=rewards-rewards.mean()
        oldp=p[acts]
        # new probs (detached for ratio denominator)
        p_new=softmax(theta)
        rho=p_new[acts]/oldp
        clip_p=np.clip(rho,1-eps,1+eps)
        use=np.where((A>0)&(rho<clip_p), True, False)
        use|= (A<0)&(rho>clip_p)
        grad=np.zeros(3)
        for i in range(B):
            if use[i]:
                coef=A[i]/oldp[i]
                grad += coef*(np.eye(3)[acts[i]] - p_new)
        theta -= lr*grad/B
    return theta

def main():
    theta=ppo_train()
    best=int(np.argmax(theta))
    print("[24] learned policy argmax = action %d (best=%d)"%(best,BEST))
    print("      logits:", np.round(theta,2))
    assert best==BEST
    return True

if __name__ == "__main__":
    main()
