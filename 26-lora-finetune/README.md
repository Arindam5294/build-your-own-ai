# 26 LoRA fine-tuning
A real **LoRA (Low-Rank Adaptation)** implementation: the weight update is
parameterized as `ΔW = B @ A` (low rank r) on top of a frozen base W0; only A and B
are trained. The effective update provably has rank ≤ r while the loss drops.
Run: `python 26-lora-finetune/main.py`
