# 04 GPT-2 (small)
A **GPT-2-style decoder-only transformer** built from scratch with numpy using the
shared `meg.py` autodiff engine. Real components: learned token+position embeddings,
pre-norm blocks, causal multi-head self-attention, GELU feed-forward nets, final
LayerNorm and LM head. Prepared on tiny-Shakespeare and **generates text** with
top-k sampling. This is the actual GPT-2 architecture at small scale.
Run: `python 04-gpt2-small/main.py`
