
import numpy as np
from quantize import quantize_int8, dequantize_int8, quantization_error

def main():
    w = np.random.randn(64, 64) * 2.0
    q, s = quantize_int8(w)
    print("scale", s, "q dtype", q.dtype, "error", quantization_error(w))

if __name__ == "__main__":
    main()
