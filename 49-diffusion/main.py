
"""Real DDPM on synthetic 8x8 images: forward noise + learned predictor + reverse sample."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from meg import Tensor, relu

def make_data(n=240, seed=0):
    rng=np.random.default_rng(seed); imgs=[]
    for i in range(n):
        im=np.zeros((8,8))
        if i%2==0:
            for a in range(8):
                for b in range(8): im[a,b]=1.0 if (a+b)%2==0 else 0.0
        else:
            im[:,:4]=1.0
        im+=rng.normal(0,0.2,im.shape)
        imgs.append(im.flatten())
    return np.array(imgs)

T=50; betas=np.linspace(0.0001,0.02,T); alphas=1-betas; abar=np.cumprod(alphas)

class Denoiser:
    def __init__(s, din=65, H=96, seed=0):
        rng=np.random.default_rng(seed)
        s.W1=Tensor(rng.normal(0,0.3,(din,H))); s.b1=Tensor(np.zeros(H))
        s.W2=Tensor(rng.normal(0,0.3,(H,64))); s.b2=Tensor(np.zeros(64))
        s.params=[s.W1,s.b1,s.W2,s.b2]
    def forward(s, xin):
        return relu(Tensor(xin)@s.W1+s.b1)@s.W2+s.b2

def train(m, data, iters=900, bs=64, lr=0.2, seed=1):
    rng=np.random.default_rng(seed); losses=[]
    for it in range(iters):
        idx=rng.integers(0,len(data),bs); x0=data[idx]
        t=rng.integers(0,T,bs); ab=abar[t][:,None]
        noise=rng.normal(0,1,x0.shape)
        xt=np.sqrt(ab)*x0+np.sqrt(1-ab)*noise
        xin=np.concatenate([xt,(t/T).astype(np.float32)[:,None]],axis=1)
        loss=((m.forward(xin)-Tensor(noise))**2).mean()
        for p in m.params: p.grad=None
        loss.backward()
        for p in m.params: p.data-=lr*p.grad
        losses.append(float(loss.data))
    return losses

def sample(m, n=10, seed=3):
    rng=np.random.default_rng(seed); out=[]
    for _ in range(n):
        x=rng.normal(0,1,64).astype(np.float32)
        for t in reversed(range(T)):
            xin=np.concatenate([x[None,:],np.array([[t/T]],np.float32)],axis=1)
            eps=m.forward(xin).data[0]
            mean=(x-betas[t]/np.sqrt(1-abar[t])*eps)/np.sqrt(1-betas[t])
            x = mean + (np.sqrt(betas[t])*rng.normal(0,1,64) if t>0 else 0.0)
        out.append(x.reshape(8,8))
    return np.array(out)

def sim(im,proto):
    a=im-im.mean(); b=proto-proto.mean()
    return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-9))

def main():
    data=make_data(); p0=data[::2].mean(0); p1=data[1::2].mean(0)
    m=Denoiser(); losses=train(m,data)
    assert losses[-1]<losses[0]
    g=sample(m); avg=float(np.mean([max(sim(im,p0),sim(im,p1)) for im in g]))
    print("[49] DDPM loss %.4f->%.4f  avg proto-sim=%.3f"%(losses[0],losses[-1],avg))
    assert avg>0.35
    return True

if __name__=="__main__": main()
