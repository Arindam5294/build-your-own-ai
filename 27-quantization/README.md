# 27 Quantization
Real **int8 symmetric quantization** applied to a weight tensor: `round(w/scale)`
saturating to int8, then dequantization. Compares per-tensor vs per-channel scales
(per-channel gives lower error).
Run: `python 27-quantization/main.py`
