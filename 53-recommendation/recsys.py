import torch
import torch.nn as nn
import torch.nn.functional as F

class TwoTower(nn.Module):
    def __init__(self, n_users, n_items, dim=8):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, dim)
        self.item_emb = nn.Embedding(n_items, dim)
    def score(self, u, i):
        return (self.user_emb(u.unsqueeze(0)) * self.item_emb(i)).sum(-1) if u.dim() == 0 else (self.user_emb(u) * self.item_emb(i)).sum(-1)

def make_data(n_users=150, n_items=80, dim=4, seed=0):
    torch.manual_seed(seed)
    U = torch.randn(n_users, dim); I = torch.randn(n_items, dim)
    return U, I, U @ I.t()

def make_positives(scores, per_user=8, seed=0):
    torch.manual_seed(seed)
    pos = []
    for u in range(scores.size(0)):
        for i in scores[u].topk(per_user).indices.tolist():
            pos.append((u, i))
    return pos

def train_ranking(pos, n_users, n_items, epochs=300, lr=1e-2, seed=0, dim=8, neg=4, margin=1.0):
    torch.manual_seed(seed)
    model = TwoTower(n_users, n_items, dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    pos_t = torch.tensor(pos, dtype=torch.long)
    all_items = torch.arange(n_items)
    for _ in range(epochs):
        idx = torch.randint(0, pos_t.size(0), (len(pos_t),))
        u = pos_t[idx, 0]; i = pos_t[idx, 1]
        neg_items = torch.randint(0, n_items, (len(pos_t), neg))
        # avoid sampling the positive item as a negative
        neg_items = neg_items % (n_items - 1)
        pos_score = model.score(u, i)
        uu = u.view(-1, 1).expand(-1, neg)
        neg_score = model.score(uu.reshape(-1), neg_items.reshape(-1)).view(-1, neg)
        loss = F.relu(margin - pos_score.view(-1, 1) + neg_score).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return model

def recommend_topk(model, user, k=10, n_items=80):
    items = torch.arange(n_items)
    with torch.no_grad():
        scores = model.score(torch.tensor(user), items)
    return scores.topk(k).indices.tolist()
