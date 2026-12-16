
import torch
import torch.nn as nn
import torch.nn.functional as F

class GatedMoE(nn.Module):
    """Gated Mixture-of-Experts layer with top-k routing."""
    def __init__(self, d_model=32, num_experts=4, top_k=2, d_ff=64):
        super().__init__()
        self.num_experts, self.top_k = num_experts, top_k
        self.gate = nn.Linear(d_model, num_experts)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))
            for _ in range(num_experts)])

    def forward(self, x):
        B, T, D = x.shape
        flat = x.view(-1, D)
        logits = self.gate(flat)                 # (B*T, E)
        topk = torch.topk(logits, self.top_k, dim=-1)
        gate_idx = topk.indices
        gate_w = F.softmax(topk.values, dim=-1)  # (B*T, k)
        out = torch.zeros_like(flat)
        for e in range(self.num_experts):
            sel = gate_idx == e                  # (B*T, k)
            rows = sel.any(dim=1)
            if rows.any():
                w = gate_w[rows].sum(dim=1)      # (nrows,)
                out[rows] += self.experts[e](flat[rows]) * w.unsqueeze(1)
        return out.view(B, T, D), gate_idx.view(B, T, self.top_k)
