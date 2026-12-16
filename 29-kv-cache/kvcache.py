import math, torch
import torch.nn as nn
import torch.nn.functional as F

class DecoderAttention(nn.Module):
    def __init__(self, d_model=32, n_head=4):
        super().__init__()
        self.d_model, self.n_head = d_model, n_head
        self.head_dim = d_model // n_head
        self.qkv = nn.Linear(d_model, 3*d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.proj_steps = 0

    def forward(self, x, cache=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(self.d_model, dim=2)
        h = self.n_head
        def resh(t): return t.view(B, T, h, self.head_dim).transpose(1,2)
        q, k, v = resh(q), resh(k), resh(v)
        self.proj_steps += T
        if cache is not None:
            k = torch.cat([cache["k"], k], dim=2)
            v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        att = q @ k.transpose(-2,-1) / math.sqrt(self.head_dim)
        Tk = k.size(2)
        mask = torch.triu(torch.full((T, Tk), float('-inf'), device=x.device), diagonal=Tk-T+1)
        att = att + mask
        y = F.softmax(att, dim=-1) @ v
        return self.proj(y.transpose(1,2).contiguous().view(B, T, C))

class MiniTransformer(nn.Module):
    def __init__(self, vocab=48, d_model=32, n_head=4):
        super().__init__()
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(512, d_model)
        self.attn = DecoderAttention(d_model, n_head)
        self.head = nn.Linear(d_model, vocab)
        self.block_size = 512
    def forward(self, idx, cache=None, positions=None):
        B, T = idx.shape
        if positions is None:
            positions = torch.arange(T, device=idx.device)
        x = self.tok(idx) + self.pos(positions)
        x = self.attn(x, cache=cache)
        return self.head(x)

def generate_without_cache(model, idx, n):
    model.attn.proj_steps = 0
    with torch.no_grad():
        for _ in range(n):
            logits = model(idx)[:, -1, :]
            idx = torch.cat([idx, logits.argmax(dim=-1, keepdim=True)], dim=1)
    return idx, model.attn.proj_steps

def generate_with_cache(model, idx, n):
    model.attn.proj_steps = 0
    P = idx.shape[1]
    cache = {"k": torch.empty(1, model.attn.n_head, 0, model.attn.head_dim),
             "v": torch.empty(1, model.attn.n_head, 0, model.attn.head_dim)}
    with torch.no_grad():
        model(idx, cache=cache, positions=torch.arange(P))
        for t in range(n):
            last = idx[:, -1:]
            logits = model(last, cache=cache, positions=torch.tensor([P+t]))[:, -1, :]
            idx = torch.cat([idx, logits.argmax(dim=-1, keepdim=True)], dim=1)
    return idx, model.attn.proj_steps, cache
