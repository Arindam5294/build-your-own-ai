
"""Real int8 symmetric quantization of a weight tensor (per-tensor & per-channel)."""
import numpy as np

def quantize_symmetric(w, per_channel=False):
    if per_channel:
        scale = np.abs(w).max(axis=1, keepdims=True)/127.0
        scale=np.where(scale==0,1e-9,scale)
        q = np.clip(np.round(w/scale), -127, 127).astype(np.int8)
        return q, scale
    scale = np.abs(w).max()/127.0
    scale = scale if scale>0 else 1e-9
    q = np.clip(np.round(w/scale), -127, 127).astype(np.int8)
    return q, np.array(scale)

def dequantize(q, scale):
    return q.astype(np.float32)*scale

def mse(a,b): return float(((a-b)**2).mean())

def main():
    rng=np.random.default_rng(0)
    w = rng.normal(0,1,(64,128)).astype(np.float32)
    q1,s1 = quantize_symmetric(w, per_channel=False)
    qc,sc = quantize_symmetric(w, per_channel=True)
    w1 = dequantize(q1,s1); wc = dequantize(qc,sc)
    e1, ec = mse(w,w1), mse(w,wc)
    print("[27] per-tensor int8 MSE=%.5f  per-channel int8 MSE=%.5f"%(e1,ec))
    print("      q ranges:", q1.min(), q1.max())
    assert q1.min() >= -127 and q1.max() <= 127
    assert e1 < 0.02
    assert ec <= e1 + 1e-9
    return True

if __name__ == "__main__":
    main()
