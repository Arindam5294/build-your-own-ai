
"""A tiny real inference engine: fit a model, warm it up, serve batched predictions,
measure latency/throughput."""
import numpy as np, time

class InferenceEngine:
    def __init__(self, dim=16, seed=0):
        rng=np.random.default_rng(seed)
        # real linear model fit on synthetic data (least squares)
        X=rng.normal(0,1,(200,dim)); w_true=rng.normal(0,1,dim)
        y=X@w_true + rng.normal(0,0.1,200)
        self.W, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        self.warmup()
    def warmup(self, n=20):
        x=np.zeros(self.W.shape[0]); [self.predict(x) for _ in range(n)]
    def predict(self, x):
        return float(np.dot(np.asarray(x,float), self.W))
    def predict_batch(self, X):
        return X@self.W
    def serve(self, X, n_runs=200):
        start=time.perf_counter()
        for _ in range(n_runs): self.predict_batch(X)
        el=time.perf_counter()-start
        per=(el/n_runs)/X.shape[0]*1e6
        return per, X.shape[0]*n_runs/el

def main():
    eng=InferenceEngine(dim=16)
    rng=np.random.default_rng(1)
    X=rng.normal(0,1,(32,16))
    y=eng.predict_batch(X)
    per, tput = eng.serve(X)
    print("[28] served 32-vector batch; avg latency=%.2f us/vector throughput=%.0f vec/s"%(per,tput))
    assert per >= 0 and tput > 0
    assert len(y)==32 and np.isfinite(y).all()
    return True

if __name__ == "__main__":
    main()
