import torch, torch.nn as nn, math

def causal_mask(sz):
    return torch.triu(torch.ones(sz, sz, dtype=torch.bool), diagonal=1)

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, h, dropout=0.1):
        super().__init__(); self.h = h; self.d_k = d_model // h
        self.Wq = nn.Linear(d_model, d_model); self.Wk = nn.Linear(d_model, d_model)
        self.Wv = nn.Linear(d_model, d_model); self.Wo = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x, mask=None):
        B, T, C = x.shape
        q = self.Wq(x).view(B, T, self.h, self.d_k).transpose(1, 2)
        k = self.Wk(x).view(B, T, self.h, self.d_k).transpose(1, 2)
        v = self.Wv(x).view(B, T, self.h, self.d_k).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_k)
        if mask is not None: scores = scores.masked_fill(mask, float("-inf"))
        attn = self.dropout(torch.softmax(scores, dim=-1))
        return self.Wo((attn @ v).transpose(1, 2).contiguous().view(B, T, C))

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__(); self.net = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))
    def forward(self, x): return self.net(x)

class TransformerBlock(nn.Module):
    def __init__(self, d_model, h, d_ff, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, h, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.n1 = nn.LayerNorm(d_model); self.n2 = nn.LayerNorm(d_model)
    def forward(self, x, mask=None):
        x = x + self.attn(self.n1(x), mask)
        x = x + self.ff(self.n2(x))
        return x

class Transformer(nn.Module):
    def __init__(self, vocab, d_model=64, h=4, layers=3, d_ff=256, ctx=64):
        super().__init__()
        self.tok = nn.Embedding(vocab, d_model); self.pos = nn.Embedding(ctx, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, h, d_ff) for _ in range(layers)])
        self.ln = nn.LayerNorm(d_model); self.head = nn.Linear(d_model, vocab)
        self.register_buffer("mask", causal_mask(ctx)); self.ctx = ctx
    def forward(self, idx):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T))
        for b in self.blocks: x = b(x, self.mask[:T, :T])
        return self.head(self.ln(x))

if __name__ == "__main__":
    m = Transformer(100)
    print("param count:", sum(p.numel() for p in m.parameters()))
    print("out shape:", m(torch.randint(0, 100, (2, 32))).shape)
