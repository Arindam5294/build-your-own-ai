
import torch
from transformer import TransformerBlock, causal_mask

def main():
    x = torch.randn(2, 8, 64)
    blk = TransformerBlock()
    mask = causal_mask(8)
    y1 = blk(x, mask=mask)
    y2 = blk(x, mask=mask, use_cache=True, cache={"k": torch.zeros(2,4,8,16), "v": torch.zeros(2,4,8,16)})
    y1.sum().backward()
    print("out shape", tuple(y1.shape))
    print("grad norm:", blk.attn.qkv.weight.grad.norm().item())

if __name__ == "__main__":
    main()
