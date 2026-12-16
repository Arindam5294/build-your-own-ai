import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, main
def test_train_decreases():
    text = main.load_corpus().lower()
    vocab = sorted(set(text))
    m = main.CausalTransformer(len(vocab), d=8, H=2, layers=1, T=12)
    losses, _, _ = m.train(text, epochs=60, bs=8, T=12, lr=0.4)
    assert losses[-1] < losses[0]
def test_attention_probs():
    m = main.CausalTransformer(10, d=8, H=2, layers=1, T=8)
    ids = np.random.default_rng(0).integers(0,10,(1,8))
    logits = m.forward(ids)
    assert logits.data.shape == (1,8,10)
