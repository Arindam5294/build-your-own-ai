# PPO-style RLHF scaffold over a frozen policy + reward model.
import torch, torch.nn as nn

def ppo_loss(logp_new, logp_old, advantages, clip=0.2):
    ratio = (logp_new - logp_old).exp()
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1 - clip, 1 + clip) * advantages
    return -torch.min(unclipped, clipped).mean()

class PolicyModule(nn.Module):
    def __init__(self, dim, n_actions):
        super().__init__()
        self.fc = nn.Linear(dim, n_actions)
    def forward(self, x):
        return self.fc(x)

class RewardModel(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Linear(dim, 1)
    def forward(self, x):
        return self.fc(x).squeeze(-1)

class RLHF:
    def __init__(self, policy, reward_model, lr=1e-2):
        self.policy = policy
        self.rm = reward_model
        self.opt = torch.optim.Adam(policy.parameters(), lr=lr)
    def step(self, states, actions, old_logp):
        logits = self.policy(states)
        logp = torch.log_softmax(logits, -1)
        logp_a = logp.gather(1, actions.unsqueeze(-1)).squeeze(-1)
        rewards = self.rm(states)
        advantages = rewards - rewards.mean()
        loss = ppo_loss(logp_a, old_logp, advantages)
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        return loss.item()

if __name__ == "__main__":
    torch.manual_seed(0)
    pol = PolicyModule(8, 4)
    rm = RewardModel(8)
    rlhf = RLHF(pol, rm)
    s = torch.randn(6, 8); a = torch.randint(0, 4, (6,)); ol = torch.randn(6).abs() + 0.1
    print("ppo loss:", rlhf.step(s, a, ol))
