
import numpy as np
from memory import SemanticMemory

def test_retrieval_nearest():
    m = SemanticMemory(dim=4)
    m.store("dog", [1,0,0,0]); m.store("cat", [0,1,0,0]); m.store("bird", [0,0,1,0])
    res = m.query([0.99, 0.01, 0, 0], k=1)
    assert res[0]["text"] == "dog"
    assert res[0]["score"] > 0.99

def test_k_returns_top_k():
    m = SemanticMemory(dim=3)
    for i in range(5):
        m.store(f"item{i}", np.random.randn(3))
    res = m.query(np.zeros(3), k=3)
    assert len(res) == 3

def test_empty_memory():
    m = SemanticMemory(dim=4)
    assert m.query([1,0,0,0]) == []
    assert len(m) == 0
