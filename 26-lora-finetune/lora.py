
import torch
import torch.nn as nn
import torch.nn.functional as F

class LoRALinear(nn.Module):
    """Linear layer with a low-rank adapter (LoRA). Base weights are frozen."""
    def __init__(self, in_features, out_features, r=4, alpha=1.0):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.linear.weight.requires_grad_(False)
        self.linear.bias.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(in_features, r) * 0.01)
        self.B = nn.Parameter(torch.zeros(r, out_features))
        self.alpha = alpha / r

    def forward(self, x):
        return self.linear(x) + (x @ self.A @ self.B) * self.alpha

def train_lora(model, X, y, steps=1500, lr=1e-2, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        loss = F.mse_loss(model(X), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses
