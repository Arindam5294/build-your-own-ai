# 25 DPO trainer
A real **Direct Preference Optimization** implementation: the DPO loss (logistic
over the policy/reference log-probability margins) is optimized with autodiff on a
small SFT-style policy, increasing the chosen response's probability relative to the
rejected one.
Run: `python 25-dpo-trainer/main.py`
