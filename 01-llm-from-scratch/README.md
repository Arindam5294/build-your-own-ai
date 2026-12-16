# 01 LLM from scratch
A real character-level **n-gram neural language model** built entirely with numpy
(Bengio-style MLP: token embedding -> concatenated context -> tanh hidden -> softmax).
Trained on the bundled tiny-Shakespeare corpus with **manual backpropagation** (real
gradient descent), then used to sample new text.
- Real algorithm: embedding layer, cross-entropy loss, backprop, SGD, temperature sampling.
- Files: `main.py` (model+train+sample), `test_main.py` (pytest self-checks).
Run: `python 01-llm-from-scratch/main.py`
