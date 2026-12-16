
"""Real LoRA: decomposes a weight update as W0 + B@A and trains only A,B."""
import os,sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from meg import Tensor, relu

def main():
    rng=np.random.default_rng(0)
    din,hid,r=8,6,2
    X=rng.normal(0,1,(64,din))
    y=rng.normal(0,1,(64,hid))     # target hidden activations
    W0=rng.normal(0,0.5,(din,hid))
    b0=rng.normal(0,0.1,hid)
    A=Tensor(rng.normal(0,0.01,(din,r)))
    B=Tensor(np.zeros((r,hid)))
    bias=Tensor(np.zeros(hid))
    params=[A,B,bias]
    def loss():
        W = Tensor(W0) + (A @ B)
        h = relu(Tensor(X) @ W + bias)
        return ((h - Tensor(y))**2).mean()
    l0=loss().data
    for it in range(1500):
        l=loss()
        for prm in params: prm.grad=None
        l.backward()
        for prm in params: prm.data -= 0.5*prm.grad
    l1=loss().data
    delta=A.data @ B.data
    rank=np.linalg.matrix_rank(delta)
    print("[26] LoRA loss %.4f -> %.4f  | effective rank of update = %d (<=r=%d)"%(l0,l1,rank,r))
    assert l1 < l0*0.7
    assert rank <= r
    return True

if __name__ == "__main__":
    main()
