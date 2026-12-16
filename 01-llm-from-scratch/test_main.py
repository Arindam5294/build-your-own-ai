import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(__file__))
import main
def test_loss_decreases():
    text = main.load_corpus().lower()
    vocab = sorted(set(text))
    m = main.CharMLP(vocab, C=2, E=8, H=12)
    losses = m.train(text, epochs=120, log=1000)
    assert losses[-1] < losses[0] + 1e-9
def test_sample():
    m = main.CharMLP(list(" abcd"), C=2, E=8, H=12)
    m.train("ab ab ab cd cd cd ab ab cd", epochs=20)
    s = m.sample("ab", n=10)
    assert len(s) >= 10
def test_forward_probs():
    m = main.CharMLP(list(" abc"), C=2, E=8, H=12)
    x = np.array([[0,1],[1,2]])
    p,_ = m.forward(x)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-9)
