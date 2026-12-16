# 33 Distillation
Real **teacher-student knowledge distillation**: a larger teacher MLP is trained on
hard labels; a smaller student is trained on the teacher's **softened logits**
(temperature-weighted KL divergence at with hard labels. The distilled student
matches the teacher better than an identically-sized from-scratch student.
Run: `python 33-distillation/main.py`
