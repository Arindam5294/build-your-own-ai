
import torch
from moe import GatedMoE

def test_shape_and_topk_routing():
    torch.manual_seed(0)
    m = GatedMoE(d_model=16, num_experts=4, top_k=2)
    x = torch.randn(2, 6, 16)
    y, routes = m(x)
    assert y.shape == x.shape
    assert routes.shape == (2, 6, 2)
    # each token is routed to exactly top_k distinct experts
    for t in range(2):
        for s in range(6):
            assert len(set(routes[t, s].tolist())) == 2

def test_backward():
    m = GatedMoE(d_model=16, num_experts=4, top_k=2)
    x = torch.randn(2, 6, 16)
    y, _ = m(x)
    y.sum().backward()
    assert m.gate.weight.grad is not None
    for ex in m.experts:
        assert ex[0].weight.grad is not None
