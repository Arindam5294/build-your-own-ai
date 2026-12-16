
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=64, n_head=4, dropout=0.0):
        super().__init__()
        self.d_model, self.n_head = d_model, n_head
        self.head_dim = d_model // n_head
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None, use_cache=False, cache=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(self.d_model, dim=2)
        h = self.n_head
        def reshape(t):
            return t.view(B, T, h, self.head_dim).transpose(1, 2)
        q, k, v = reshape(q), reshape(k), reshape(v)
        if use_cache and cache is not None:
            k = torch.cat([cache["k"], k], dim=2)
            v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        att = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        if mask is not None:
            att = att.masked_fill(mask == 0, float("-inf"))
        att = self.dropout(F.softmax(att, dim=-1))
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)

class TransformerBlock(nn.Module):
    def __init__(self, d_model=64, n_head=4, d_ff=256, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_head, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))

    def forward(self, x, mask=None, use_cache=False, cache=None):
        a = self.attn(self.ln1(x), mask=mask, use_cache=use_cache, cache=cache)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x

def causal_mask(T, device="cpu"):
    m = torch.tril(torch.ones(T, T, device=device)).view(1, 1, T, T)
    return m.bool()
