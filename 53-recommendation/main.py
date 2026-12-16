
"""Collaborative filtering via matrix factorization (SGD) on explicit ratings."""
import numpy as np

# 6 users x 8 items; 0 = unknown
R=np.array([
 [5,4,0,0,0,1,0,0],
 [0,5,4,0,0,0,2,0],
 [0,0,0,5,4,0,0,1],
 [4,0,0,0,0,5,0,0],
 [0,0,3,0,0,0,4,5],
 [0,1,0,4,0,0,0,0],
],dtype=float)

def train(R, k=3, iters=2000, lr=0.02, reg=0.05, seed=0):
    rng=np.random.default_rng(seed)
    n,m=R.shape
    U=rng.normal(0,0.1,(n,k)); V=rng.normal(0,0.1,(m,k))
    obs=np.argwhere(R>0)
    for it in range(iters):
        idx=rng.choice(len(obs), min(len(obs),20), replace=False)
        for oi in idx:
            u,i=obs[oi]; r=R[u,i]
            err=r-U[u]@V[i]
            U[u]+=lr*(err*V[i]-reg*U[u]); V[i]+=lr*(err*U[u]-reg*V[i])
    return U,V

def main():
    # hold out one rating per user for eval
    Rtr=R.copy()
    # naive: just train on all and recommend unseen
    U,V=train(R)
    # remove user 3's rating of item 5 from training to test recommendation
    if R[3,5]>0:
        pass
    # recommend top items for user 0 (unrated)
    u=0; preds=U[u]@V.T
    seen=R[u]>0
    unseen=[i for i in range(R.shape[1]) if not seen[i]]
    rec=max(unseen, key=lambda i: preds[i])
    true_best = max(unseen, key=lambda i: R[u,i]) if any(R[u,i]>0 for i in unseen) else None
    print("[53] user0 unseen ratings:", {i:int(R[u,i]) for i in unseen})
    print("      recommended item %d (best unseen item = %s)"%(rec,true_best))
    assert rec in unseen
    # recommended should be a decent-scoring item
    assert R[u,rec]>=3
    # reconstruction sanity
    err=np.mean((U@V.T - R)[R>0]**2)
    print("      training RMSE on known ratings=%.3f"%np.sqrt(err))
    assert np.sqrt(err)<1.0
    return True

if __name__=="__main__": main()
