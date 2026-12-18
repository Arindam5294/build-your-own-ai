import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import torch
from kvcache import MiniTransformer, generate_without_cache, generate_with_cache

def test_kvcache_outputs_identical():
    torch.manual_seed(0)
    m = MiniTransformer()
    start = torch.tensor([[3, 1, 4]], dtype=torch.long)
    full, _ = generate_without_cache(m, start, 15)
    cch, _, _ = generate_with_cache(m, start, 15)
    assert torch.equal(full, cch)

def test_cache_reduces_recompute():
    torch.manual_seed(0)
    m = MiniTransformer()
    start = torch.tensor([[1, 2, 3]], dtype=torch.long)
    _, p_full = generate_without_cache(m, start, 20)
    _, p_cache, cache = generate_with_cache(m, start, 20)
    assert p_cache < p_full
    assert cache["k"].size(2) == 23

def test_cache_grows_linearly():
    torch.manual_seed(0)
    m = MiniTransformer()
    start = torch.tensor([[9, 9]], dtype=torch.long)
    _, _, cache = generate_with_cache(m, start, 8)
    assert cache["k"].size(2) == 10
    assert cache["v"].size(2) == 10
