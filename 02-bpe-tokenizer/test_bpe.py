
from bpe import BPETokenizer

CORPUS = ("low low low low low lower lowest newest newest newest new "
          "newer newer newest low low low lower lower lower newest newest "
          "the the the then then then there there here here hello hello") * 30

def test_learns_merges():
    tok = BPETokenizer(num_merges=60)
    tok.train(CORPUS)
    assert len(tok.merges) > 0
    assert len(tok.ranks) == len(tok.merges)

def test_roundtrip_exact():
    tok = BPETokenizer(num_merges=60)
    tok.train(CORPUS)
    for s in ["low lower newest the then here hello",
              "the quick brown fox jumps over the lazy dog",
              "BPE: encoding & decoding round-trip 123!"]:
        assert tok.decode(tok.encode(s)) == s

def test_deterministic():
    tok = BPETokenizer(num_merges=60)
    tok.train(CORPUS)
    assert tok.encode("hello world") == tok.encode("hello world")
