import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import torch
from ddpm import make_blobs, train_ddpm, DDPM, T

def test_noise_adds_progressively():
    d = DDPM()
    x0 = torch.randn(16, 2)
    _, e0 = d.noise(x0, torch.zeros(16, dtype=torch.long))
    _, e1 = d.noise(x0, torch.full((16,), T-1, dtype=torch.long))
    assert (e1 - x0).pow(2).mean() > (e0 - x0).pow(2).mean()

def test_samples_near_data_clusters():
    data = make_blobs()
    d = train_ddpm(data, epochs=150)
    s = d.sample(300)
    centers = torch.tensor([[2.0,2.0],[-2.0,2.0],[0.0,-2.0]])
    dists = torch.cdist(s, centers).min(dim=1).values
    cov = (dists < 1.2).float().mean().item()
    print("coverage", cov)
    assert cov > 0.5

def test_sample_stats_reasonable():
    data = make_blobs()
    d = train_ddpm(data, epochs=150)
    s = d.sample(200)
    assert torch.isfinite(s).all()
    assert abs(s.mean().item()) < 1.2
