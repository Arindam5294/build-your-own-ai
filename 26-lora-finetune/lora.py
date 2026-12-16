import torch, torch.nn as nn

class LoRALayer(nn.Module):
    def __init__(self, in_f, out_f, r=4, alpha=8):
        super().__init__()
        self.A = nn.Parameter(torch.randn(in_f, r) * 0.01)
        self.B = nn.Parameter(torch.zeros(r, out_f))
        self.scale = alpha / r
    def forward(self, x): return x @ (self.A @ self.B) * self.scale

class LoRALinear(nn.Module):
    def __init__(self, in_f, out_f, r=4, alpha=8):
        super().__init__()
        self.base = nn.Linear(in_f, out_f)
        self.lora = LoRALayer(in_f, out_f, r, alpha)
        self.base.weight.requires_grad = False
        self.base.bias.requires_grad = False
    def forward(self, x): return self.base(x) + self.lora(x)

def merge_weights(layer):
    # merge LoRA into base for inference (free of LoRA adj.)
    with torch.no_grad():
        layer.base.weight += (layer.lora.A @ layer.lora.B) * layer.lora.scale
    return layer

if __name__ == "__main__":
    torch.manual_seed(0)
    m = LoRALinear(32, 32, r=4)
    out = m(torch.randn(4, 32))
    print("LoRA out:", out.shape, "| trainable:", sum(p.numel() for p in m.parameters() if p.requires_grad))
    merge_weights(m); print("merged OK")
