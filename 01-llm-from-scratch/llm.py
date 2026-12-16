import torch, torch.nn as nn, torch.nn.functional as F

class Block(nn.Module):
    def __init__(self, n_emb, n_head):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_emb)
        self.ln2 = nn.LayerNorm(n_emb)
        self.attn = nn.MultiheadAttention(n_emb, n_head, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(n_emb, 4*n_emb), nn.GELU(), nn.Linear(4*n_emb, n_emb))
    def forward(self, x):
        attn, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x), need_weights=False)
        x = x + attn
        return x + self.mlp(self.ln2(x))

class TinyLM(nn.Module):
    def __init__(self, vocab, n_emb=64, n_head=4, n_layers=3, ctx=64):
        super().__init__()
        self.tok = nn.Embedding(vocab, n_emb)
        self.pos = nn.Embedding(ctx, n_emb)
        self.blocks = nn.Sequential(*[Block(n_emb, n_head) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(n_emb)
        self.head = nn.Linear(n_emb, vocab)
        self.ctx = ctx
    def forward(self, idx):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        return self.head(self.ln(self.blocks(x)))

def train(text, steps=500, lr=3e-3, ctx=64, seed=0):
    torch.manual_seed(seed)
    data = text.encode("utf-8")
    vocab = sorted(set(data))
    stoi = {c: i for i, c in enumerate(vocab)}
    ids = torch.tensor([stoi[c] for c in data], dtype=torch.long)
    ctx = min(ctx, len(ids) - 1)
    m = TinyLM(len(vocab), ctx=ctx)
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    for it in range(steps):
        i = (it % (len(ids) - ctx))
        x = ids[i:i+ctx].unsqueeze(0)
        y = ids[i+1:i+ctx+1]
        loss = F.cross_entropy(m(x).view(-1, len(vocab)), y)
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 100 == 0:
            print(f"step {it} loss {loss.item():.4f}")
    return m, stoi, vocab

if __name__ == "__main__":
    model, stoi, vocab = train("hello world hello again world hello", steps=300)
    print("trained OK, vocab size:", len(vocab))
