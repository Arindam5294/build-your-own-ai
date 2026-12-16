import torch, torch.nn as nn, torch.nn.functional as F

def distill_loss(student_logits, teacher_logits, T=3.0):
    # KL divergence between softened distributions
    p = F.log_softmax(student_logits / T, dim=-1)
    q = F.softmax(teacher_logits / T, dim=-1)
    return F.kl_div(p, q, reduction="batchmean") * (T ** 2)

def distill(student, teacher, data, lr=1e-2, epochs=50):
    opt = torch.optim.Adam(student.parameters(), lr=lr)
    for _ in range(epochs):
        s = student(data); t = teacher(data).detach()
        loss = distill_loss(s, t)
        opt.zero_grad(); loss.backward(); opt.step()
    return loss.item()

class Net(nn.Module):
    def __init__(self, hidden): super().__init__(); self.fc = nn.Linear(16, hidden); self.out = nn.Linear(hidden, 4)
    def forward(self, x): return self.out(F.relu(self.fc(x)))

if __name__ == "__main__":
    torch.manual_seed(0)
    teacher = Net(64); student = Net(8)
    data = torch.randn(16, 16)
    print("distill loss:", distill(student, teacher, data))
