
import torch
from lora import LoRALinear, train_lora

def _setup():
    torch.manual_seed(0)
    X = torch.randn(200, 16)
    W = torch.randn(16, 4)
    b = torch.randn(4)
    y = X @ W + b
    model = LoRALinear(16, 4, r=4)
    return X, y, model

def test_lora_fits_target():
    X, y, model = _setup()
    base_w_before = model.linear.weight.clone()
    losses = train_lora(model, X, y, steps=1500)
    assert losses[-1] < losses[0]
    assert losses[-1] < 1.0
    assert torch.allclose(model.linear.weight, base_w_before, atol=1e-9)

def test_only_adapter_params_update():
    X, y, model = _setup()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    opt.zero_grad()
    loss = torch.nn.functional.mse_loss(model(X), y)
    loss.backward()
    assert model.linear.weight.grad is None
    assert model.A.grad is not None and model.B.grad is not None
