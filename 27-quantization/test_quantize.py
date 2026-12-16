
import numpy as np
from quantize import quantize_int8, dequantize_int8, quantization_error

def test_roundtrip_dtype_and_shape():
    w = np.random.randn(32, 32) * 3.0
    q, s = quantize_int8(w)
    assert q.shape == w.shape
    assert q.dtype == np.int8
    w_hat = dequantize_int8(q, s)
    assert w_hat.shape == w.shape
    assert np.isfinite(w_hat).all()

def test_error_small_for_wide_range():
    w = np.random.randn(128, 128) * 10.0
    assert quantization_error(w) < 0.05

def test_positive_negative_preserved():
    w = np.array([[1.0, -2.0, 0.0, 5.0]])
    q, s = quantize_int8(w)
    assert q[0, 0] > 0 and q[0, 1] < 0 and q[0, 2] == 0
