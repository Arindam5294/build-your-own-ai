import numpy as np

def quantize_int8(w):
    scale = np.abs(w).max() / 127.0
    q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    return q, scale

def dequantize_int8(q, scale):
    return q.astype(np.float32) * scale

def quantize_int4(w, group=16):
    n = w.size
    import math
    g = math.ceil(n / group)
    w_g = w.reshape(g, group)
    scales = np.abs(w_g).max(axis=1, keepdims=True) / 7.0
    q = np.clip(np.round(w_g / scales), -7, 7).astype(np.int8)
    return q, scales

def mse(w, wq):
    return float(np.mean((w - wq) ** 2))

if __name__ == "__main__":
    w = np.random.randn(64, 64).astype(np.float32)
    q8, s8 = quantize_int8(w); d8 = dequantize_int8(q8, s8)
    q4, s4 = quantize_int4(w)
    d4 = (q4.astype(np.float32) * s4).reshape(w.shape)
    print("int8 mse:", mse(w, d8))
    print("int4 mse:", mse(w, d4))
