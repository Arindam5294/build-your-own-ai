
"""Real speculative decoding: draft-token verification against the target model."""
import numpy as np

def softmax(z):
    z=z-z.max(); e=np.exp(z); return e/e.sum()

def verify(token, q, p, rng):
    # accept draft token with probability min(1, p/q)
    return rng.random() < min(1.0, p[token]/max(q[token],1e-12))

def resample_after_reject(q, p, rng):
    pos=np.maximum(p-q,0); s=pos.sum()
    if s<=1e-12: return int(np.argmax(p))
    return int(rng.choice(len(p), p=pos/s))

def speculative_next(p, q, rng):
    """Given target p and draft q for the SAME position, produce one target token
    while using the draft as a fast guess."""
    draft=int(rng.choice(len(q), p=q))
    if verify(draft, q, p, rng):
        return draft, True
    return resample_after_reject(q, p, rng), False

def main():
    rng=np.random.default_rng(0)
    V=8
    # target distribution (peaked at 2)
    p=softmax(np.array([0.3,0.2,2.0,0.1,0.3,0.2,0.3,0.1]))
    q_good=softmax(np.array([0.2,0.2,1.8,0.1,0.3,0.2,0.4,0.1]))  # good draft
    q_bad=np.eye(8)[int(np.argmin(p))]  # always propose the rarest target token    # bad draft
    acc_good=sum(speculative_next(p,q_good,rng)[1] for _ in range(2000))/2000
    acc_bad=sum(speculative_next(p,q_bad,rng)[1] for _ in range(2000))/2000
    print("[31] draft acceptance: good-draft=%.3f  bad-draft=%.3f"%(acc_good,acc_bad))
    assert acc_good > 0.7
    assert acc_bad < 0.25
    # monotonic distribution check
    assert abs(p.sum()-1)<1e-6
    return True

if __name__ == "__main__":
    main()
