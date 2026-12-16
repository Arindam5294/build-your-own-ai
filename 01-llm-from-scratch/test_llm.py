
import torch
from llm import CharLM, CharTokenizer, train

CORPUS = "the quick brown fox jumps over the lazy dog the cat sat on the mat "*40

def test_shapes_and_forward():
    tok = CharTokenizer(CORPUS)
    m = CharLM(tok.vocab_size)
    x = torch.tensor([tok.encode("the quick")], dtype=torch.long)
    logits = m(x)
    assert logits.shape == (1, 9, tok.vocab_size)

def test_training_decreases_loss():
    tok = CharTokenizer(CORPUS)
    m = CharLM(tok.vocab_size, embd=64, n_head=2, n_layer=2, block_size=32)
    losses = train(m, tok, CORPUS, steps=80, block_size=32)
    assert losses[-1] < losses[0]

def test_generation_valid_tokens():
    tok = CharTokenizer(CORPUS)
    m = CharLM(tok.vocab_size, embd=64, n_head=2, n_layer=2, block_size=32)
    train(m, tok, CORPUS, steps=60, block_size=32)
    start = torch.tensor([tok.encode("the")], dtype=torch.long)
    out = m.generate(start, 40, temperature=0.8)[0].tolist()
    s = tok.decode(out)
    assert len(s) >= 40
    assert all(c in tok.chars for c in s)
