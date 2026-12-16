import torch, torch.nn as nn
from torch.nn import functional as F

class CausalSelfAttention(nn.Module):
    def __init__(self, C, n_head, dropout=0.1):
        super().__init__(); self.n_head = n_head; self.C = C
        self.c_attn = nn.Linear(C, 3*C)
        self.c_proj = nn.Linear(C, C); self.attn_dropout = nn.Dropout(dropout)
    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, C//self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C//self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C//self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))

class MLP(nn.Module):
    def __init__(self, C, dropout=0.1):
        super().__init__()
        self.c_fc = nn.Linear(C, 4*C); self.c_proj = nn.Linear(4*C, C)
        self.dropout = nn.Dropout(dropout); self.gelu = nn.GELU()
    def forward(self, x): return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))

class Block(nn.Module):
    def __init__(self, C, n_head):
        super().__init__()
        self.ln_1 = nn.LayerNorm(C); self.attn = CausalSelfAttention(C, n_head)
        self.ln_2 = nn.LayerNorm(C); self.mlp = MLP(C)
    def forward(self, x): return self.mlp(self.ln_2(x + self.attn(self.ln_1(x))))

GPT2_CONFIGS = {
    "gpt2": dict(n_layer=12, n_head=12, n_embd=768, block_size=1024, vocab_size=50257),
    "gpt2-small": dict(n_layer=12, n_head=12, n_embd=768, block_size=1024, vocab_size=50257),
}

class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__(); self.cfg = cfg
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(cfg["vocab_size"], cfg["n_embd"]),
            wpe=nn.Embedding(cfg["block_size"], cfg["n_embd"]),
            h=nn.ModuleList([Block(cfg["n_embd"], cfg["n_head"]) for _ in range(cfg["n_layer"])]),
            ln_f=nn.LayerNorm(cfg["n_embd"])))
        self.lm_head = nn.Linear(cfg["n_embd"], cfg["vocab_size"], bias=False)
        self.apply(self._init)
    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            torch.nn.init.normal_(m.weight, mean=0.0, std=0.02)
    def forward(self, idx):
        B, T = idx.shape; assert T <= self.cfg["block_size"]
        x = self.transformer.wte(idx) + self.transformer.wpe(torch.arange(T))
        for block in self.transformer.h: x = block(x)
        return self.lm_head(self.transformer.ln_f(x))

if __name__ == "__main__":
    cfg = GPT2_CONFIGS["gpt2-small"]
    m = GPT(cfg)
    print("GPT-2 small params (M):", sum(p.numel() for p in m.parameters())/1e6)
