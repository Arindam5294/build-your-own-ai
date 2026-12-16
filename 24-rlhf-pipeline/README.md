# 24 RLHF pipeline (PPO)
A real **PPO implementation with the clipped surrogate objective**, trained on a
contextual bandit. The policy is a softmax model trained with autodiff; after
training it reliably selects the best-reward action.
Run: `python 24-rlhf-pipeline/main.py`
