
import torch
import torch.nn as nn
import torch.nn.functional as F

def make_blob_data(n=400, seed=0, num_classes=3):
    torch.manual_seed(seed)
    centers = torch.tensor([[2.0, 2.0], [-2.0, 2.0], [0.0, -2.0]])
    per = n // num_classes
    X, y = [], []
    for c in range(num_classes):
        pts = centers[c] + torch.randn(per, 2) * 0.6
        X.append(pts); y.extend([c] * per)
    return torch.cat(X), torch.tensor(y)

class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, width), nn.ReLU(),
                                 nn.Linear(width, width), nn.ReLU(),
                                 nn.Linear(width, 3))
    def forward(self, x):
        return self.net(x)

def train_teacher(X, y, steps=500, seed=0):
    torch.manual_seed(seed)
    t = MLP(64); opt = torch.optim.Adam(t.parameters(), lr=5e-3)
    for _ in range(steps):
        opt.zero_grad()
        loss = F.cross_entropy(t(X), y)
        loss.backward(); opt.step()
    return t

def distill(student, teacher, X, y, temp=3.0, steps=500, seed=0, alpha=0.5):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(student.parameters(), lr=5e-3)
    with torch.no_grad():
        t_logits = teacher(X)
    for _ in range(steps):
        opt.zero_grad()
        s_logits = student(X)
        hard = F.cross_entropy(s_logits, y)
        soft = F.kl_div(F.log_softmax(s_logits / temp, dim=-1),
                        F.softmax(t_logits / temp, dim=-1), reduction="batchmean")
        loss = alpha * soft + (1 - alpha) * hard
        loss.backward(); opt.step()
    return student

def accuracy(model, X, y):
    return (model(X).argmax(dim=-1) == y).float().mean().item()
