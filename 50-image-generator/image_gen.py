import torch, torch.nn as nn

class Generator(nn.Module):
    def __init__(self, latent=8, img=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent, 128), nn.ReLU(), nn.Linear(128, img), nn.Tanh())
    def forward(self, z):
        return self.net(z).view(-1, 1, 8, 8)

class Discriminator(nn.Module):
    def __init__(self, img=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(img, 128), nn.ReLU(), nn.Linear(128, 1))
    def forward(self, x):
        return self.net(x.view(x.size(0), -1))

def train_gan(G, D, data, epochs=100, lr=1e-3):
    g_opt = torch.optim.Adam(G.parameters(), lr=lr)
    d_opt = torch.optim.Adam(D.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        z = torch.randn(data.size(0), 8)
        fake = G(z)
        d_loss = (criterion(D(data), torch.ones_like(D(data)))
                  + criterion(D(fake.detach()), torch.zeros_like(D(data))))
        d_opt.zero_grad()
        d_loss.backward()
        d_opt.step()
        g_loss = criterion(D(fake), torch.ones_like(D(data)))
        g_opt.zero_grad()
        g_loss.backward()
        g_opt.step()
    return g_loss.item(), d_loss.item()

if __name__ == "__main__":
    torch.manual_seed(0)
    G = Generator()
    D = Discriminator()
    data = torch.randn(16, 1, 8, 8)
    gl, dl = train_gan(G, D, data, epochs=50)
    print("GAN done: G=%.3f D=%.3f" % (gl, dl))
