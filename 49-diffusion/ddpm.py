import torch
import torch.nn as nn
import torch.nn.functional as F

T = 50

def linear_beta_schedule(T, beta_start=1e-4, beta_end=0.02):
    return torch.linspace(beta_start, beta_end, T)

class Denoiser(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.time_emb = nn.Linear(1, hidden)
        self.net = nn.Sequential(
            nn.Linear(2 + hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 2))
    def forward(self, x, t):
        te = F.relu(self.time_emb(t.float().view(-1,1)))
        return self.net(torch.cat([x, te], dim=-1))

class DDPM(nn.Module):
    def __init__(self, T=T):
        super().__init__()
        self.T = T
        betas = linear_beta_schedule(T)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", 1 - betas)
        arr = torch.ones(T + 1)
        arr[1:] = torch.cumprod(self.alphas, 0)
        self.register_buffer("alpha_bar", arr)   # alpha_bar[t] = prod_{s<t} alpha_s
        self.denoiser = Denoiser()

    def noise(self, x0, t):
        a = self.alpha_bar[t].view(-1,1)
        eps = torch.randn_like(x0)
        return torch.sqrt(a)*x0 + torch.sqrt(1-a)*eps, eps

    def train_step(self, x0, opt):
        b = x0.size(0)
        t = torch.randint(0, self.T, (b,))
        x_t, _ = self.noise(x0, t)
        loss = F.mse_loss(self.denoiser(x_t, t), x0)
        opt.zero_grad(); loss.backward(); opt.step()
        return loss.item()

    def sample(self, n, device="cpu"):
        x = torch.randn(n, 2, device=device)
        with torch.no_grad():
            for t in range(self.T - 1, -1, -1):
                tt = torch.full((n,), t, device=device)
                x0h = self.denoiser(x, tt)
                if t == 0:
                    x = x0h
                    break
                a_t = self.alpha_bar[t]; a_prev = self.alpha_bar[t-1]
                al_t = self.alphas[t]; be_t = self.betas[t]
                coef0 = torch.sqrt(a_prev) * be_t / (1 - a_t)
                coef1 = torch.sqrt(al_t) * (1 - a_prev) / (1 - a_t)
                mu = coef0 * x0h + coef1 * x
                var = (1 - a_prev) / (1 - a_t) * be_t
                x = mu + torch.sqrt(var) * torch.randn_like(x)
        return x

def make_blobs(n=600, seed=0):
    torch.manual_seed(seed)
    centers = torch.tensor([[2.0,2.0],[-2.0,2.0],[0.0,-2.0]])
    per = n // 3
    pts = [centers[c] + torch.randn(per, 2)*0.6 for c in range(3)]
    return torch.cat(pts)

def train_ddpm(data, epochs=150, batch=128, seed=0):
    torch.manual_seed(seed)
    d = DDPM()
    opt = torch.optim.Adam(d.parameters(), lr=1e-3)
    for _ in range(epochs):
        idx = torch.randint(0, data.size(0), (batch,))
        d.train_step(data[idx], opt)
    return d
