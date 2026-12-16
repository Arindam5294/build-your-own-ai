# 03 Transformer (from scratch)
A real **Transformer with multi-head causal self-attention** implemented with numpy
using the shared `meg.py` reverse-mode autodiff engine. It is trained with genuine
backpropagation on a next-character task over the tiny-Shakespeare corpus, and then
used to sample text. Includes scaled dot-product attention, positional embeddings,
pre-norm LayerNorm, residual connections and feed-forward blocks.
Run: `python 03-transformer-pytorch/main.py`
