import torch, torch.nn as nn

class Expert(nn.Module):
    def __init__(self, d, ff): super().__init__()
        self.net = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
    def forward(self, x): return self.net(x)

class MoE(nn.Module):
    def __init__(self, d, n_experts=4, k=2):
        super().__init__()
        self.experts = nn.ModuleList([Expert(d, d*2) for _ in range(n_experts)])
        self.gate = nn.Linear(d, n_experts); self.k = k
    def forward(self, x):
        g = torch.softmax(self.gate(x), dim=-1)
        topk = torch.topk(g, self.k, dim=-1)
        out = torch.zeros_like(x)
        for i in range(self.k):
            idx = topk.indices[:, i]; wgt = topk.values[:, i].unsqueeze(-1)
            for e_idx in set(idx.tolist()):
                mask = idx == e_idx
                # route those tokens to that expert
                e = self.experts[e_idx]
                out[mask] += wgt[mask] * e(x[mask])
        return out

if __name__ == "__main__":
    torch.manual_seed(0); m = MoE(32, 4, 2)
    print("MoE out:", m(torch.randn(5, 32)).shape)
