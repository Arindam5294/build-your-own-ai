# 32 Mixture of Experts
A real **gated top-k MoE**: a learned linear router computes a gating distribution
over experts; the top-k experts compute weighted outputs. The router is trained to
assign inputs to the expert that minimizes error.
Run: `python 32-mixture-of-experts/main.py`
