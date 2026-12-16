import torch, torch.nn as nn, torch.nn.functional as F

class RewardModel(nn.Module):
    def __init__(self, base_emb, hidden=32):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(base_emb, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    def forward(self, x): return self.head(x).squeeze(-1)
    def train_pairwise(self, preferred, rejected, lr=1e-2, epochs=100):
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        for _ in range(epochs):
            rp = self(preferred); rr = self(rejected)
            loss = -F.logsigmoid((rp - rr).mean())
            opt.zero_grad(); loss.backward(); opt.step()
        return loss.item()

if __name__ == "__main__":
    torch.manual_seed(0)
    rm = RewardModel(8)
    pref = torch.randn(4, 8); rej = torch.randn(4, 8) - 0.5
    print("loss:", rm.train_pairwise(pref, rej))
