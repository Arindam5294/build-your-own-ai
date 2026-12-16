import torch, torch.nn.functional as F

def dpo_loss(policy_logps, ref_logps, beta=0.1, label=1.0):
    log_diff = (policy_logps - ref_logps).mean() * beta
    if label == 1.0:
        return -F.logsigmoid(log_diff).mean(), log_diff
    else:
        return -F.logsigmoid(-log_diff).mean(), -log_diff

def train_dpo(model, ref_model, pref_prompts, rej_prompts, lr=1e-3, epochs=50):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        p_logp = model(pref_prompts); r_logp = ref_model(pref_prompts)
        # (simplified batch: pair each)
        loss, _ = dpo_loss(p_logp, r_logp)
        opt.zero_grad(); loss.backward(); opt.step()
    return loss.item()

class MLP(torch.nn.Module):
    def __init__(self, dim): super().__init__(); self.fc = torch.nn.Linear(dim, 1)
    def forward(self, x): return self.fc(x).squeeze(-1)

if __name__ == "__main__":
    torch.manual_seed(0)
    model = MLP(16); ref = MLP(16); ref.load_state_dict(model.state_dict())
    p = torch.randn(8, 16); r = torch.randn(8, 16) - 0.3
    print("dpo loss:", train_dpo(model, ref, p, r))
