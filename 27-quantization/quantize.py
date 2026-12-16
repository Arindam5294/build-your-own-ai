
import numpy as np

def quantize_int8(w):
    """Symmetric int8 quantization: w -> (q, scale)."""
    scale = float(np.abs(w).max()) / 127.0 if w.size else 1.0
    if scale == 0:
        scale = 1.0
    q = np.clip(np.rint(w / scale), -127, 127).astype(np.int8)
    return q, scale

def dequantize_int8(q, scale):
    return q.astype(np.float32) * scale

def quantization_error(w):
    q, s = quantize_int8(w)
    w_hat = dequantize_int8(q, s)
    err = np.linalg.norm(w - w_hat) / (np.linalg.norm(w) + 1e-12)
    return err
