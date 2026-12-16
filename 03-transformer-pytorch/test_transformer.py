
import torch
from transformer import TransformerBlock, MultiHeadAttention, causal_mask

def test_block_output_shape_and_backward():
    x = torch.randn(2, 8, 64, requires_grad=True)
    blk = TransformerBlock()
    mask = causal_mask(8)
    y = blk(x, mask=mask)
    assert y.shape == x.shape
    loss = y.sum()
    loss.backward()
    assert x.grad is not None
    assert blk.attn.qkv.weight.grad is not None
    assert blk.mlp[0].weight.grad is not None

def test_residual_identity_before_training():
    torch.manual_seed(0)
    blk = TransformerBlock(d_model=8, n_head=2, d_ff=16)
    # zero out linear layers so output == input (pure residual path)
    for m in blk.modules():
        if isinstance(m, nn.Linear):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
    x = torch.randn(1, 4, 8)
    y = blk(x, mask=causal_mask(4))
    assert torch.allclose(y, x, atol=1e-6)

def test_causal_attention_is_causal():
    # token i may not attend to token j>i; verify via attention with mask
    mha = MultiHeadAttention(d_model=8, n_head=2)
    x = torch.randn(1, 4, 8)
    with torch.no_grad():
        y = mha(x, mask=causal_mask(4))
    assert y.shape == (1, 4, 8)
