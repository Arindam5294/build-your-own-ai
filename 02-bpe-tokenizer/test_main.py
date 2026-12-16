import sys, os; sys.path.insert(0, os.path.dirname(__file__))
import main
def test_roundtrip():
    b = main.BPE(num_merges=30); b.train("the quick brown fox jumps over the lazy dog "*40)
    for w in ["the","quick","lazy","over"]:
        assert b.decode(b.encode(w)) == w
def test_merges_learned():
    b = main.BPE(num_merges=20); b.train("ab ab ab ab cd cd cd cd ab cd")
    assert len(b.merges) > 0
