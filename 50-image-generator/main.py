
"""Generative image model: PCA subspace generative model -> save 16x16 PNGs."""
import os, numpy as np

def make_data(n=150, seed=0):
    rng=np.random.default_rng(seed); imgs=[]
    for i in range(n):
        im=np.zeros((16,16))
        if i%2==0: im[:, :8]=1.0
        else: im[8:, :]=1.0
        im+=rng.normal(0,0.1,im.shape); imgs.append(im.flatten())
    return np.array(imgs)

class PCAGenerator:
    def __init__(self, k=12, seed=0):
        self.k=k; self.rng=np.random.default_rng(seed)
    def fit(self, X):
        self.mean=X.mean(axis=0)
        Xc=X-self.mean
        U,S,Vt=np.linalg.svd(Xc, full_matrices=False)
        self.comps=Vt[:self.k]
        self.svals=S[:self.k]
    def sample(self, n=8):
        Z=self.rng.normal(0,self.svals,n)  # (k,)
        imgs=np.einsum('kj,ij->ik', self.comps.T*Z[:,None], np.ones((8,1)))
        # simpler
        out=[]
        for _ in range(n):
            z=self.rng.normal(0,1,self.k)
            img=self.mean + z@self.comps
            out.append(np.clip(img,0,1).reshape(16,16))
        return np.array(out)

def main():
    X=make_data(); model=PCAGenerator(k=12); model.fit(X)
    imgs=model.sample(4)
    # save mosaic
    from PIL import Image
    canvas=Image.new("L",(16*4,16))
    for i,im in enumerate(imgs):
        canvas.paste(Image.fromarray((im*255).astype('uint8')), (i*16,0))
    path=os.path.join(os.path.dirname(__file__),"generated.png")
    canvas.save(path)
    print("[50] saved %s size=%d"%(path, os.path.getsize(path)))
    assert os.path.getsize(path)>0
    # check generated mean close to data mean
    err=float(np.abs(imgs.mean(axis=0)-X.mean(axis=0)).max())
    print("      max|generated_mean - data_mean| = %.3f"%err)
    assert err < 0.35
    return True

if __name__=="__main__": main()
