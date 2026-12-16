import torch, torch.nn as nn

def cosine_beta_schedule(timesteps, s=0.008):
    steps = torch.arange(timesteps + 1, dtype=torch.float32) / timesteps + s
    alphas = torch.cos(steps * torch.pi / 2) ** 2
    alphas = alphas / alphas[0]
    betas = 1 - alphas[1:] / alphas[:-1]
    return torch.clamp(betas, 0.0001, 0.02)

class SimpleUNet(nn.Module):
    def __init__(self, in_c=1, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c + 1, hidden, 3, padding=1), nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.SiLU(),
            nn.Conv2d(hidden, in_c, 3, padding=1))
    def forward(self, x, t):
        t = t.float().view(-1, 1, 1, 1) / 1000
        return self.net(torch.cat([x, t.expand(-1, 1, x.shape[2], x.shape[3])], dim=1))

class DDPM:
    def __init__(self, timesteps=1000, model=None):
        self.T = timesteps
        self.betas = cosine_beta_schedule(timesteps)
        self.alphas = 1 - self.betas
        self.alpha_bar = torch.cumprod(self.alphas, 0)
        self.model = model or SimpleUNet()
    def q_sample(self, x0, t, noise=None):
        noise = noise if noise is not None else torch.randn_like(x0)
        a = self.alpha_bar[t].view(-1, 1, 1, 1)
        return a.sqrt() * x0 + (1 - a).sqrt() * noise, noise
    def train_step(self, x0, opt, t=None):
        if t is None:
            t = torch.randint(0, self.T, (x0.shape[0],))
        noise = torch.randn_like(x0)
        x_noisy, _ = self.q_sample(x0, t, noise)
        loss = nn.functional.mse_loss(self.model(x_noisy, t), noise)
        opt.zero_grad()
        loss.backward()
        opt.step()
        return loss.item()

if __name__ == "__main__":
    torch.manual_seed(0)
    ddpm = DDPM(10)
    opt = torch.optim.Adam(ddpm.model.parameters(), lr=1e-3)
    x0 = torch.randn(2, 1, 8, 8)
    print("ddpm train loss:", ddpm.train_step(x0, opt, t=torch.tensor([3, 5])))
